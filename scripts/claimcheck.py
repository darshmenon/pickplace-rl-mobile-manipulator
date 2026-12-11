#!/usr/bin/env python3
"""Check numbers in the README against the result files they came from. Offline, stdlib only.

    claimcheck.py [--readme README.md] [--also FILE ...] [--runs RUNS_DIR] [--dag DIR]

One line per claim: OK, MISMATCH or NOT CHECKABLE (the data is not there). Exit 1 on any MISMATCH,
0 otherwise, so CI can run it. Two checks:
  level table   the in-bin counts of the level 1 table in the README against the results.jsonl of
                each run folder under RUNS_DIR (folders named level1, level1b, ...); the data is
                local, so without --runs this check says NOT CHECKABLE
  dagger 400    the 400 seed DAgger vs clone paragraph (successes, paired split, McNemar p)
                against clone.csv and dagger.csv in DIR (default docs/results/dag8000)
"""
import argparse
import csv
import importlib.util
import os
import re
import sys
from math import comb

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_level_table(text):
    """{'level 1b': {0.0: 14, 0.5: 13}} from the 'Mobile pick task' table rows."""
    out = {}
    for line in text.split('\n'):
        m = re.match(r'\|\s*(level \w+)\s*\|[^|]*\|(.*)\|\s*$', line)
        if not m:
            continue
        cells = [c.strip() for c in m.group(2).split('|')]
        if len(cells) != 4:
            continue
        out[m.group(1)] = {d: int(c) for d, c in zip((0.0, 0.5, 1.0, 1.5), cells) if c.isdigit()}
    return out


def mcnemar_exact(only_a, only_b):
    """Two sided exact McNemar p from the two discordant counts."""
    n, k = only_a + only_b, min(only_a, only_b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def read_success(path):
    """{seed: success} from a failure benchmark per-seed csv."""
    with open(path) as f:
        return {int(r['seed']): r['success'] == '1' for r in csv.DictReader(f)}


def check_levels(readme, runs_dir):
    """List of (claim, status, detail) for the level table."""
    claims = parse_level_table(readme)
    if not runs_dir or not os.path.isdir(runs_dir):
        return [('level table', 'NOT CHECKABLE', 'no --runs directory with the results files')]
    rt = _load('results_table')
    out = []
    for label, by_d in sorted(claims.items()):
        folder = os.path.join(runs_dir, label.replace(' ', ''))
        got = {r[1]: r[3] for r in rt.rows(folder)}
        if not got:
            out.append((label, 'NOT CHECKABLE', f'no results in {folder}'))
            continue
        for d, n in sorted(by_d.items()):
            ok = got.get(d) == n
            out.append((f'{label} D={d:g}', 'OK' if ok else 'MISMATCH',
                        f'README {n}, results {got.get(d)}'))
    return out


def check_dagger(readme, dag_dir):
    """List of (claim, status, detail) for the 400 seed paragraph."""
    paths = [os.path.join(dag_dir, n) for n in ('clone.csv', 'dagger.csv')]
    m = re.search(r'the clone succeeded on (\d+) of (\d+).*?DAgger round 2 on (\d+) of (\d+)'
                  r'.*?(\d+) seeds fail only for the clone, (\d+) only for DAgger.*?'
                  r'p = ([0-9.]+)', readme, re.S)
    if not m:
        return [('dagger 400', 'NOT CHECKABLE', 'paragraph not found in the README')]
    if not all(os.path.exists(p) for p in paths):
        return [('dagger 400', 'NOT CHECKABLE', f'csv files missing in {dag_dir}')]
    c, d = read_success(paths[0]), read_success(paths[1])
    if set(c) != set(d):
        return [('dagger 400', 'MISMATCH', 'the two csv files cover different seeds')]
    sc, sd = sum(c.values()), sum(d.values())
    only_c = sum(c[s] and not d[s] for s in c)
    only_d = sum(d[s] and not c[s] for s in c)
    p = mcnemar_exact(only_d, only_c)
    rc, rd, n, w1, w2, ps = (int(m.group(1)), int(m.group(3)), int(m.group(2)),
                             int(m.group(5)), int(m.group(6)), m.group(7))
    # the README says 'fail only for the clone' = clone fails, DAgger succeeds
    fail_only_c = sum((not c[s]) and d[s] for s in c)
    fail_only_d = sum((not d[s]) and c[s] for s in c)
    return [
        ('dagger 400 successes', 'OK' if (rc, rd, n) == (sc, sd, len(c)) else 'MISMATCH',
         f'README clone {rc}, DAgger {rd}, n {n}; csv {sc}, {sd}, {len(c)}'),
        ('dagger 400 paired split', 'OK' if (w1, w2) == (fail_only_c, fail_only_d) else 'MISMATCH',
         f'README {w1} and {w2}; csv {fail_only_c} and {fail_only_d}'),
        ('dagger 400 McNemar p', 'OK' if abs(float(ps) - round(p, len(ps.split(".")[1]))) < 1e-9
         else 'MISMATCH', f'README {ps}; csv {p:.6f}')]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--readme', default=os.path.join(_HERE, '..', 'README.md'))
    ap.add_argument('--also', nargs='*', default=[os.path.join(_HERE, '..', 'docs', 'experiments.md')],
                    help='more files whose text is checked too (the sections moved out of the README)')
    ap.add_argument('--runs')
    ap.add_argument('--dag', default=os.path.join(_HERE, '..', 'docs', 'results', 'dag8000'))
    args = ap.parse_args(argv)
    try:
        readme = open(args.readme).read()
        for extra in args.also:
            if os.path.exists(extra):
                readme += '\n' + open(extra).read()
    except OSError as e:
        print(f'cannot read the README: {e}', file=sys.stderr)
        return 2
    rows = check_levels(readme, args.runs) + check_dagger(readme, args.dag)
    for claim, status, detail in rows:
        print(f'{status:14s} {claim}: {detail}')
    return 1 if any(s == 'MISMATCH' for _, s, _ in rows) else 0


if __name__ == '__main__':
    sys.exit(main())
