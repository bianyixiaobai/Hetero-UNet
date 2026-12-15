"""Regression: the F-Mean scorer must reproduce archived six-group results exactly.

Recomputes selected archived cases with score.make_one (the same code path used
for F-Mean) and compares every field against output/six_eval_20261214/results.
Also runs the 12 SurfaceDice reference comparisons. Run this locally before any
server scoring run; it needs nibabel/scipy/pandas but no GPU.

Usage:
  python selftest.py [--six-eval ../../output/six_eval_20261214] [--cases 1 28] [--groups A F]
"""
import argparse
import csv
import math
from pathlib import Path
import tempfile

from metric_core import validate
from score import make_one


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--six-eval', type=Path,
                        default=Path(__file__).resolve().parents[2] / 'output' / 'six_eval_20261214')
    parser.add_argument('--cases', nargs='+', type=int, default=[1, 28])
    parser.add_argument('--groups', nargs='+', default=['A', 'F'])
    args = parser.parse_args()
    data = args.six_eval / 'data'
    assert data.is_dir(), data
    hashes = {(r['group'], r['case']): r['sha256']
              for r in csv.DictReader(open(data / 'manifest.csv', encoding='utf-8-sig'))}
    validate()
    with tempfile.TemporaryDirectory(prefix='fmean_selftest_') as tmp:
        results = Path(tmp)
        one = make_one(data, results, args.groups, hashes)
        for n in args.cases:
            one(n)
            case = 'FLARETs_%04d' % n
            with open(results / (case + '.csv'), encoding='utf-8', newline='') as f:
                got = {(r['case'], r['group'], r['organ']): r for r in csv.DictReader(f)}
            with open(args.six_eval / 'results' / (case + '.csv'), encoding='utf-8', newline='') as f:
                want = {(r['case'], r['group'], r['organ']): r for r in csv.DictReader(f)
                        if r['group'] in args.groups}
            assert set(got) == set(want), (case, 'key mismatch')
            fields = 0
            for key, expected in want.items():
                actual = got[key]
                assert set(actual) == set(expected), (key, 'column mismatch')
                for column, value in expected.items():
                    other = actual[column]
                    if value == '' or other == '':
                        assert value == other, (key, column, value, other)
                    else:
                        try:
                            a, b = float(value), float(other)
                        except ValueError:
                            assert value == other, (key, column, value, other)
                        else:
                            assert math.isclose(a, b, rel_tol=0, abs_tol=1e-9), (key, column, value, other)
                    fields += 1
            print(f'PASS {case} groups={args.groups} rows={len(want)} fields={fields}', flush=True)
    print('SELFTEST PASSED: scorer is numerically identical to the archived six-group pipeline')


if __name__ == '__main__':
    main()
