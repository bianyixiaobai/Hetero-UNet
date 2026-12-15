"""F-Mean external-50 inference, geometry checks and DSC/NSD source tables.

Protocol locked to the stage-two/six-group evaluation:
  nnUNetv2_predict_from_modelfolder -f all -chk checkpoint_best.pth
  --disable_tta -step_size 0.5 -npp 1 -nps 1
  DSC via abdomen_DSC_Eval.py, NSD via nsd_parallel.py (same evaluation code).

No training, no checkpoint selection, no tuning, no shutdown, no OSS here.
With --data-dir the verified masks/CSVs are assembled into an existing
six_eval-style data directory (GT and the comparison groups already present)
so score.py and paired.py can run on the combined layout.

Usage (server):
  python predict.py --model-folder /hy-tmp/.../nnUNetTrainerMambaUNetBlockMeanRes__nnUNetPlans__3d_fullres \
      --images /hy-tmp/.../imagesVal --gt /hy-tmp/.../labelsVal \
      --eval-code /hy-tmp/flare/Hetero-UNet/evaluation \
      --out /hy-tmp/fmean_eval --data-dir /hy-tmp/fmean_eval/data
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ORGANS = ['Liver', 'RK', 'Spleen', 'Pancreas', 'Aorta', 'IVC', 'RAG', 'LAG',
          'Gallbladder', 'Esophagus', 'Stomach', 'Duodenum', 'LK']


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            value.update(block)
    return value.hexdigest()


def run(command, logfile, env):
    print('COMMAND', json.dumps(command), flush=True)
    with Path(logfile).open('ab', buffering=0) as stream:
        subprocess.run(command, env=env, check=True, stdout=stream, stderr=subprocess.STDOUT,
                       stdin=subprocess.DEVNULL)


def inspect_predictions(folder, cases):
    import nibabel as nib
    import numpy as np
    expected = {row['id'] + '.nii.gz' for row in cases}
    assert {p.name for p in folder.glob('*.nii.gz')} == expected
    rows = []
    for row in cases:
        prediction = folder / (row['id'] + '.nii.gz')
        seg, gt = nib.load(prediction), nib.load(row['gt'])
        assert seg.shape == gt.shape and np.allclose(seg.affine, gt.affine, rtol=0, atol=1e-4), row['id']
        assert np.allclose(seg.header.get_zooms(), gt.header.get_zooms(), rtol=0, atol=1e-5), row['id']
        values = np.asanyarray(seg.dataobj)
        assert np.issubdtype(values.dtype, np.integer) and values.min() >= 0 and values.max() <= 13
        assert np.any(values > 0), row['id']
        rows.append({'case': row['id'], 'bytes': prediction.stat().st_size,
                     'sha256': sha(prediction), 'shape': list(seg.shape), 'geometry_matches_gt': True})
        del values, seg, gt
    return rows


def metrics_table(path, metric, cases):
    import numpy as np
    import pandas as pd
    frame = pd.read_csv(path).set_index('Name').sort_index()
    expected = sorted(row['id'] + '.nii.gz' for row in cases)
    assert frame.index.is_unique and list(frame.index) == expected
    assert list(frame.columns) == [organ + '_' + metric for organ in ORGANS]
    data = frame.to_numpy()
    assert data.shape == (len(cases), 13) and np.isfinite(data).all() and (data >= 0).all() and (data <= 1).all()
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-folder', required=True, type=Path)
    parser.add_argument('--images', required=True, type=Path)
    parser.add_argument('--gt', required=True, type=Path)
    parser.add_argument('--eval-code', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--group', default='F-Mean')
    parser.add_argument('--checkpoint', default='checkpoint_best.pth')
    parser.add_argument('--data-dir', type=Path, default=None)
    parser.add_argument('--nsd-workers', type=int, default=2)
    parser.add_argument('--cases', type=int, default=50)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    images = sorted(args.images.glob('*_0000.nii.gz'))
    assert len(images) == args.cases == len(list(args.images.glob('*.nii.gz'))), (len(images), args.cases)
    cases = []
    for image in images:
        case_id = image.name[:-len('_0000.nii.gz')]
        gt = args.gt / (case_id + '.nii.gz')
        assert gt.is_file(), gt
        cases.append({'id': case_id, 'image': str(image), 'gt': str(gt)})

    scripts = {'DSC': args.eval_code / 'abdomen_DSC_Eval.py',
               'NSD': args.eval_code / 'nsd_parallel.py'}
    if not scripts['NSD'].is_file():
        scripts['NSD'] = Path(__file__).resolve().parents[2] / 'evaluation' / 'nsd_parallel.py'
    for script in scripts.values():
        if not script.is_file():
            raise FileNotFoundError(script)

    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               nnUNet_compile='false', WANDB_MODE='disabled', CUDA_VISIBLE_DEVICES='0',
               PYTHONUNBUFFERED='1')
    predictions = args.out / 'predictions'
    start = time.monotonic()
    run(['nnUNetv2_predict_from_modelfolder', '-i', str(args.images), '-o', str(predictions),
         '-m', str(args.model_folder), '-f', 'all', '-chk', args.checkpoint,
         '--disable_tta', '-step_size', '0.5', '-npp', '1', '-nps', '1',
         '--disable_progress_bar'], args.out / 'predict.log', env)
    rows = inspect_predictions(predictions, cases)
    (args.out / 'prediction_validation.json').write_text(
        json.dumps({'status': 'passed', 'cases': rows}, indent=2) + '\n', encoding='utf-8')

    summary = {'group': args.group, 'cases': len(cases), 'checkpoint': args.checkpoint,
               'model_folder': str(args.model_folder),
               'macro_definition': 'mean over the same 50 cases and 13 equally weighted organs'}
    metric_env = env.copy()
    metric_env['PYTHONPATH'] = str(args.eval_code) + os.pathsep + env.get('PYTHONPATH', '')
    for metric, script in scripts.items():
        csv_path = args.out / (args.group + '_' + metric + '.csv')
        command = [sys.executable, str(script),
                   '--gt_path', str(args.gt), '--seg_path', str(predictions),
                   '--save_path', str(csv_path)]
        if metric == 'NSD':
            command += ['--workers', str(args.nsd_workers)]
        run(command, args.out / (metric + '.log'), metric_env)
        frame = metrics_table(csv_path, metric, cases)
        summary[metric + '_percent'] = float(frame.to_numpy().mean() * 100)
        summary[metric + '_per_organ_percent'] = {k: float(v * 100) for k, v in frame.mean().items()}
    summary['inference_geometry_and_metrics_seconds'] = round(time.monotonic() - start, 2)

    if args.data_dir is not None:
        data = args.data_dir
        assert (data / 'GT').is_dir(), 'assemble requires an existing six_eval-style data dir with GT'
        manifest_path = data / 'manifest.csv'
        with manifest_path.open(encoding='utf-8-sig', newline='') as f:
            existing = list(csv.DictReader(f))
        assert not any(r['group'] == args.group for r in existing), 'group already assembled; refusing to overwrite'
        for row in cases:
            gt_data = data / 'GT' / (row['id'] + '.nii.gz')
            assert gt_data.is_file() and sha(gt_data) == sha(Path(row['gt'])), row['id']
        target = data / args.group
        target.mkdir(exist_ok=True)
        (data / 'score').mkdir(exist_ok=True)
        new_rows = []
        for row in rows:
            name = row['case'] + '.nii.gz'
            shutil.copyfile(predictions / name, target / name)
            new_rows.append({'group': args.group, 'case': row['case'], 'bytes': row['bytes'],
                             'sha256': row['sha256'], 'source': 'f_mean_predict'})
        for metric in ('DSC', 'NSD'):
            shutil.copyfile(args.out / (args.group + '_' + metric + '.csv'),
                            data / 'score' / (args.group + '_' + metric + '.csv'))
        fieldnames = ['group', 'case', 'bytes', 'sha256', 'source']
        with manifest_path.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames)
            writer.writeheader()
            writer.writerows(existing)
            writer.writerows(new_rows)
        summary['assembled_into'] = str(data)

    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
