"""Paired bootstrap analysis for F-Mean, protocol-identical to six_eval analyse.py.

Protocol (copied from output/six_eval_20261214/analyse.py, sha256
a560322c735c2c2d411fafd5181443d28ac8ebabee19b0276c74cfb7bd360c25):
  * per case: mean difference over the organs where BOTH groups have a valid
    surface (gt>0 and pred>0); then equal-weight mean over the 50 cases;
  * 20,000 case-level bootstrap resamples, numpy default_rng(1234), percentile
    95% interval; no multiplicity correction; single-seed exploratory reading;
  * DSC/NSD/BF/recall/precision in percentage points, distances in mm;
  * macro tables average organs within case first, then cases.

Default comparisons answer the two F-Mean questions plus the F-A regression:
  F - F-Mean   (learned weights vs fixed equal weights)
  F-Mean - A   (grouped history reuse itself)
  F - A        (must reproduce the archived interval when --verify-archive given)

Usage:
  python paired.py --results /path/results --volumes /path/volumes.csv \
      --out /path/tables [--comparisons F:F-Mean F-Mean:A F:A] \
      [--verify-archive /path/six_eval_20261214/tables/paired.csv]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def save(t, out, name, index=False):
    t.to_csv(out / (name + '.csv'), index=index, encoding='utf-8-sig', float_format='%.9g')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', required=True, type=Path)
    parser.add_argument('--volumes', required=True, type=Path,
                        help='organ size classes; copy unchanged from six_eval (training-label derived)')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--comparisons', nargs='+', default=['F:F-Mean', 'F-Mean:A', 'F:A'])
    parser.add_argument('--cases', type=int, default=50)
    parser.add_argument('--verify-archive', type=Path, default=None)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    x = pd.concat([pd.read_csv(f) for f in sorted(args.results.glob('FLARETs*.csv'))], ignore_index=True)
    groups = list(dict.fromkeys(x.group))
    n_pairs_total = args.cases * 13
    assert len(x) == n_pairs_total * len(groups) and not x.duplicated(['case', 'organ', 'group']).any()
    assert x.groupby(['case', 'group']).size().eq(13).all() and x.groupby('group').case.nunique().eq(args.cases).all()
    assert x.groupby(['case', 'organ'])['gt'].nunique().max() == 1
    assert np.isfinite(x[['DSC', 'NSD']]).all().all()
    for k in ['DSC', 'NSD']:
        d = (x[k] - x[k + '_source']).abs()
        print(k, 'max error', d.max(), (d > .000050001).sum())
        assert d.max() <= .000050001
    valid = (x['gt'] > 0) & (x.pred > 0)
    assert (x[['HD95', 'ASSD', 'BF1', 'BF2', 'BF3']].notna().all(axis=1) == valid).all()
    assert np.isfinite(x.loc[valid, ['HD95', 'ASSD', 'BF1', 'BF2', 'BF3']]).all().all()
    assert (x.loc[valid, 'BF1'] <= x.loc[valid, 'BF2']).all() and (x.loc[valid, 'BF2'] <= x.loc[valid, 'BF3']).all()
    x = x.merge(pd.read_csv(args.volumes)[['organ', 'size']], on='organ', validate='many_to_one')
    save(x, args.out, 'raw')
    x['DSC'] = x.DSC_source; x['NSD'] = x.NSD_source
    pct = 'DSC NSD BF1 BF2 BF3 recall precision boundary_recall2 boundary_precision2'.split()
    x[pct] = 100 * x[pct]
    cols = 'DSC NSD ASSD HD95 BF1 BF2 BF3 recall precision ratio boundary_recall2 boundary_precision2 fp_ml fn_ml FP_cc FN_cc FP_cc100 FN_cc100'.split()
    for key, cond in dict(GT_positive=x['gt'] > 0, valid=valid, miss=x.category == 'empty_pred', disjoint=x.category == 'no_overlap', emptyFP=x.category == 'empty_GT_FP', GT_empty=x['gt'] == 0, hit=x.tp > 0, low_recall=x.recall < 50, under=x.ratio < .5, over=x.ratio > 1.5).items():
        x[key] = cond.astype(int)
    counts = 'GT_positive valid miss disjoint emptyFP GT_empty hit low_recall under over'.split()

    def stats(by, macro=False):
        g = x.groupby(by, sort=False)
        m = x.groupby(by + ['case'])[cols].mean().groupby(level=list(range(len(by)))).mean() if macro else g[cols].mean()
        z = m.join(g[counts].sum())
        z['hit_pct'] = 100 * z.hit / z.GT_positive
        z['emptyFP_pct'] = 100 * z.emptyFP / z.GT_empty.replace(0, np.nan)
        return z.reset_index()

    for keys, name, macro in [(['group'], 'overall', True), (['group', 'case'], 'case', False), (['group', 'organ'], 'organ', False), (['group', 'size'], 'size', True)]:
        t = stats(keys, macro); save(t, args.out, name)
        if name == 'overall':
            print(t[['group', 'DSC', 'NSD', 'ASSD', 'HD95', 'BF2', 'recall', 'precision'] + counts].round(4).to_string(index=False))
    save(x[(x.category != 'overlap') | (x.recall < 50) | (x.ratio < .5) | (x.ratio > 1.5)], args.out, 'events')

    comp = [tuple(c.split(':')) for c in args.comparisons]
    for gs in comp:
        assert len(gs) == 2 and all(g in groups for g in gs), (gs, groups)
    lookup = {g: x[x.group == g].set_index(['case', 'organ'])[cols].sort_index() for g in groups}
    sizes = pd.read_csv(args.volumes).set_index('organ')['size']
    rows = []; paircases = []; pairorg = []; pairsize = []; loo = []
    for gs in comp:
        name = ' - '.join(gs)
        y = lookup[gs[0]] - lookup[gs[1]]
        z = y.groupby(level=0).mean()
        paircases.append(z.assign(comparison=name))
        pairorg.append(y.groupby(level=1).mean().assign(comparison=name, n_valid=y.ASSD.groupby(level=1).count()))
        ys = y.reset_index(); ys['size'] = ys.organ.map(sizes)
        pairsize.append(ys.groupby(['size', 'case'])[cols].mean().groupby(level=0).mean().assign(comparison=name))
        for organ in sizes.index:
            loo.append(dict(comparison=name, omitted=organ, **y[y.index.get_level_values(1) != organ].groupby(level=0).mean().mean().to_dict()))
        for k in cols[:12]:
            v = z[k].dropna().to_numpy()
            idx = np.random.default_rng(1234).integers(0, len(v), (20000, len(v)))
            lo, hi = np.quantile(v[idx].mean(1), [.025, .975])
            rows.append(dict(comparison=name, metric=k, n=len(v), pairs=y[k].notna().sum(), excluded=n_pairs_total - y[k].notna().sum(), delta=v.mean(), median=np.median(v), lo=lo, hi=hi, positive=(v > 1e-10).sum(), negative=(v < -1e-10).sum(), ties=(abs(v) <= 1e-10).sum()))
    for arr, name in [(paircases, 'paired_case'), (pairorg, 'paired_organ'), (pairsize, 'paired_size')]:
        save(pd.concat(arr).reset_index(), args.out, name)
    save(pd.DataFrame(loo), args.out, 'leave_one_organ_out')
    t = pd.DataFrame(rows); save(t, args.out, 'paired')
    print(t[t.metric.isin(['DSC', 'NSD', 'ASSD', 'HD95', 'BF2'])].round(4).to_string(index=False))

    if args.verify_archive is not None:
        archive = pd.read_csv(args.verify_archive)
        checked = 0
        for r in archive.itertuples():
            match = t[(t.comparison == r.comparison) & (t.metric == r.metric)]
            if match.empty:
                continue
            y = match.iloc[0]
            assert np.allclose([y.delta, y.lo, y.hi], [r.delta, r.lo, r.hi], atol=1e-8), (r.comparison, r.metric)
            checked += 1
        assert checked > 0, 'no overlapping comparisons with archive'
        print(f'Archive regression verified on {checked} metric rows')


if __name__ == '__main__':
    main()
