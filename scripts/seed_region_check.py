"""Out-of-sample check of the corner region (x>=0.612, |y|>=0.018) found on seeds 7000-7199.
Uses the failed-seed lists in docs/ (and the 6000 set in docs/failure_benchmark_fresh_*_6000.md).
  cd src/pickplace_rl_mobile && python3 ../../scripts/seed_region_check.py"""
import re
import numpy as np
from scipy.stats import fisher_exact

D = '../../docs/'
SETS = {
    '5000': (5000, D + 'failure_benchmark.md', D + 'failure_benchmark_dagger.md'),
    '6000': (6000, D + 'failure_benchmark_fresh_clone_6000.md', D + 'failure_benchmark_fresh_dagger_6000.md'),  # noqa: E501
    '7000': (7000, D + 'failure_benchmark_fresh_clone_7000.md', D + 'failure_benchmark_fresh_dagger_7000.md'),  # noqa: E501
}


def failed(p):
    return set(map(int, re.findall(r'\d+', open(p).read().split('Failed seeds:')[1].split('\n')[0])))


def start(seed):
    rng = np.random.default_rng(seed)
    return 0.6 + rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03) * 1.0


def inreg(s):
    x, y = start(s)
    return x >= 0.612 and abs(y) >= 0.018


tot = {'clone': [0, 0, 0, 0], 'dag': [0, 0, 0, 0]}  # fail_in, n_in, fail_out, n_out
for name, (s0, cf, df) in SETS.items():
    seeds = range(s0, s0 + 200)
    reg = [s for s in seeds if inreg(s)]
    for pol, f in (('clone', failed(cf)), ('dag', failed(df))):
        fin = len([s for s in f if inreg(s)])
        fout = len(f) - fin
        print('%s %s: region %d seeds, failures in region %d (%.3f), outside %d of %d (%.3f)' % (
            name, pol, len(reg), fin, fin / len(reg), fout, 200 - len(reg), fout / (200 - len(reg))))
        t = tot[pol]
        t[0] += fin; t[1] += len(reg); t[2] += fout; t[3] += 200 - len(reg)
for pol, t in tot.items():
    odds, p = fisher_exact([[t[0], t[1] - t[0]], [t[2], t[3] - t[2]]])
    print('pooled %s: in region %d/%d, outside %d/%d, Fisher p %.4f' % (pol, t[0], t[1], t[2], t[3], p))
o = {k: v for k, v in tot.items()}
