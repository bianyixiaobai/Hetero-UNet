"""Seven-metric scoring for F-Mean against any archived groups, six_eval layout.

Data layout (identical to output/six_eval_20261214):
  <data>/GT/FLARETs_XXXX.nii.gz
  <data>/<group>/FLARETs_XXXX.nii.gz
  <data>/score/<group>_DSC.csv and <group>_NSD.csv   (Name + 13 organ columns)
  <data>/manifest.csv                                (group,case,bytes,sha256,source)

Row logic, axial GT cropping for Aorta/IVC/Esophagus (labels 5/6/10), empty-organ
conventions, tolerances and the DSC/NSD source cross-check are copied verbatim
from output/six_eval_20261214/evaluate.py (sha256 in metric_core.py). Outputs
<out>/FLARETs_XXXX.csv with the same schema as the archived results/.

Usage:
  python score.py --data /path/data --groups A F F-Mean --out /path/results [--workers 8]
"""
import argparse
import csv
import hashlib
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy.ndimage as nd

from metric_core import organs, tol, distances, measure, components, validate


def table(data, g, m):
    with open(data / 'score' / f'{g}_{m}.csv', encoding='utf-8-sig') as f:
        rd = csv.DictReader(f)
        assert rd.fieldnames == ['Name'] + [x + '_' + m for x in organs]
        return {r['Name']: [float(r[x + '_' + m]) for x in organs] for r in rd}


def make_one(data, results, groups, hashes):
    def one(n):
        st = time.time(); case = 'FLARETs_%04d' % n; name = case + '.nii.gz'; out = results / (case + '.csv')
        if out.exists(): return
        def load(g):
            path = data / g / name; assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[g, case]
            img = nib.load(path); return np.asarray(img.dataobj, dtype=np.uint8), tuple(map(float, img.header.get_zooms()))
        gt, s = load('GT'); v = np.prod(s); gb = nd.find_objects(gt, max_label=13)
        rows = []
        for g in groups:
            pr, sp = load(g); assert sp == s and pr.shape == gt.shape
            pb = nd.find_objects(pr, max_label=13)
            dsc = table(data, g, 'DSC')[name]; nsd = table(data, g, 'NSD')[name]
            for j, o in enumerate(organs):
                i = j + 1; boxes = [b for b in (gb[j], pb[j]) if b]
                roi = [slice(min(p[k].start for p in boxes), max(p[k].stop for p in boxes)) for k in range(3)] if boxes else [slice(0, 1)] * 3
                if i in (5, 6, 10) and gb[j]: roi[2] = slice(gb[j][2].start, gb[j][2].stop - 1)
                x = gt[tuple(roi)] == i; y = pr[tuple(roi)] == i
                a = int(x.sum()); b = int(y.sum()); tp = int((x & y).sum()); fn = a - tp; fp = b - tp
                cat = ('both_empty' if not b else 'empty_GT_FP') if not a else ('empty_pred' if not b else 'no_overlap' if not tp else 'overlap')
                res = dict(case=case, group=g, organ=o, label=i, category=cat, gt=a, pred=b, tp=tp, fp=fp, fn=fn, gt_ml=a * v / 1000, pred_ml=b * v / 1000, fp_ml=fp * v / 1000, fn_ml=fn * v / 1000,
                           recall=tp / a if a else None, precision=tp / b if b else None, ratio=b / a if a else None,
                           DSC_source=dsc[j], NSD_source=nsd[j], DSC=2 * tp / (a + b) if a + b else 1., NSD=float(not (a or b)))
                if a and b:
                    res.update(measure(distances(x, y, s), tol[j]))
                for err, m in [('FP', y & ~x), ('FN', x & ~y)]:
                    res[err + '_cc'], res[err + '_cc100'] = components(m, v)
                for key in ('DSC', 'NSD'):
                    if abs(res[key] - res[key + '_source']) > .000050001: print('DIFF', case, g, o, key, res[key], res[key + '_source'], flush=True)
                rows.append(res)
            del pr
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with out.with_suffix('.part').open('w', newline='') as f:
            w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
        out.with_suffix('.part').replace(out)
        print(case, len(rows), round(time.time() - st, 1), flush=True)
    return one


def score_case(n, *, data, results, groups, hashes):
    # A nested closure cannot be pickled by ProcessPoolExecutor.
    return make_one(data, results, groups, hashes)(n)


def main():
    from functools import partial
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--groups', nargs='+', required=True)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=int(os.environ.get('WORKERS', 8)))
    parser.add_argument('--cases', type=int, default=50)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    hashes = {(r['group'], r['case']): r['sha256']
              for r in csv.DictReader(open(args.data / 'manifest.csv', encoding='utf-8-sig'))}
    validate()
    one = partial(score_case, data=args.data, results=args.out, groups=args.groups, hashes=hashes)
    with ProcessPoolExecutor(args.workers) as ex:
        list(ex.map(one, range(1, args.cases + 1)))
    print('FINISHED')


if __name__ == '__main__':
    main()
