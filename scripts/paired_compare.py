"""Paired comparison of two per-seed benchmark CSVs (no sim).

Reads the seed,success columns written by failure_benchmark --per-seed, matches seeds,
and prints both success rates with Wilson intervals, the discordant counts and the exact
two-sided McNemar (binomial sign test) p value.

  python3 scripts/paired_compare.py a.csv b.csv
"""
import csv
import math
import sys


def load(path):
    with open(path) as f:
        return {int(r['seed']): int(r['success']) for r in csv.DictReader(f)}


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_exact(only_a, only_b):
    """Two-sided exact p for discordant pairs only_a (A succeeds, B fails) and only_b."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(a, b):
    seeds = sorted(set(a) & set(b))
    only_a = sum(1 for s in seeds if a[s] and not b[s])
    only_b = sum(1 for s in seeds if b[s] and not a[s])
    ka = sum(a[s] for s in seeds)
    kb = sum(b[s] for s in seeds)
    return {'n': len(seeds), 'a': ka, 'b': kb, 'only_a': only_a, 'only_b': only_b,
            'p': mcnemar_exact(only_a, only_b),
            'wilson_a': wilson(ka, len(seeds)), 'wilson_b': wilson(kb, len(seeds))}


def main(argv):
    if len(argv) != 3:
        sys.exit(__doc__)
    r = compare(load(argv[1]), load(argv[2]))
    print('paired seeds %d' % r['n'])
    print('A %d/%d  Wilson %.3f to %.3f' % (r['a'], r['n'], *r['wilson_a']))
    print('B %d/%d  Wilson %.3f to %.3f' % (r['b'], r['n'], *r['wilson_b']))
    print('only A %d, only B %d, McNemar exact p %.4f' % (r['only_a'], r['only_b'], r['p']))


if __name__ == '__main__':
    main(sys.argv)
