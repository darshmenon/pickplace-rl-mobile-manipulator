#!/usr/bin/env python3
"""Re-score a level 1 run against its hashed pass rule. Offline, stdlib only.

    rescore.py RUN_DIR --distance 0 --need 16 --seeds 500-519

RUN_DIR holds the rule (PASS_RULE.md with PASS_RULE.sha256 or PASS_RULE.md.sha, or RULE.md with
RULE.sha256, sha256sum format) and results.jsonl. The verdict is by the true pose field `in_bin`
of the records, never the env success flag. The script refuses to give a verdict when the hash
does not match, a seed is missing or repeated, or a seed lies outside the range the rule allows.
The numbers `--distance`, `--need` and `--seeds` are taken from the rule text by the person
running this; they are not parsed.

Exit 0 PASS, 1 FAIL, 2 the run cannot be scored (and why).
"""
import argparse
import hashlib
import json
import os
import sys


def sha256_file(path):
    """Hex sha256 of a file."""
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def check_hash(run_dir):
    """None when the rule file matches its sha256 file, else the reason.

    Accepts PASS_RULE.md with PASS_RULE.sha256 or PASS_RULE.md.sha (earlier runs), and RULE.md
    with RULE.sha256 (the later runs).
    """
    for rule_name, hash_names in (('PASS_RULE.md', ('PASS_RULE.sha256', 'PASS_RULE.md.sha')),
                                  ('RULE.md', ('RULE.sha256',))):
        rule = os.path.join(run_dir, rule_name)
        names = [n for n in hash_names if os.path.exists(os.path.join(run_dir, n))]
        if not os.path.exists(rule) or not names:
            continue
        try:
            want = open(os.path.join(run_dir, names[0])).read().split()[0]
            got = sha256_file(rule)
        except (OSError, IndexError) as e:
            return f'cannot check the rule hash: {e}'
        if want == got:
            return None
        return f'{rule_name} changed after it was hashed ({got[:12]} vs {want[:12]})'
    return 'cannot check the rule hash: no rule file with a hash file'


def score(records, distance, need, lo, hi):
    """(verdict, in_bin, n, reason). verdict None means the run cannot be scored."""
    rows = [r for r in records if abs(r.get('distance', -1) - distance) < 1e-9]
    seeds = [r.get('seed') for r in rows]
    if len(set(seeds)) != len(seeds):
        return None, 0, len(rows), 'a seed appears more than once'
    expected = set(range(lo, hi + 1))
    if set(seeds) != expected:
        miss, extra = sorted(expected - set(seeds)), sorted(set(seeds) - expected)
        return None, 0, len(rows), f'seeds do not match the rule, missing {miss} outside {extra}'
    n_in = sum(1 for r in rows if r.get('in_bin') is True)
    return n_in >= need, n_in, len(rows), ''


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('run_dir')
    p.add_argument('--distance', type=float, required=True)
    p.add_argument('--need', type=int, required=True)
    p.add_argument('--seeds', required=True, help='first-last, for example 500-519')
    args = p.parse_args(argv)
    try:
        lo, hi = (int(x) for x in args.seeds.split('-'))
    except ValueError:
        print('--seeds must look like 500-519', file=sys.stderr)
        return 2
    bad = check_hash(args.run_dir)
    if bad:
        print('CANNOT SCORE', bad)
        return 2
    records = []
    try:
        with open(os.path.join(args.run_dir, 'results.jsonl')) as f:
            for line in f:
                line = line.strip()
                if line.startswith('{'):
                    try:
                        records.append(json.loads(line))
                    except ValueError:
                        pass
    except OSError as e:
        print('CANNOT SCORE', e)
        return 2
    verdict, n_in, n, why = score(records, args.distance, args.need, lo, hi)
    if verdict is None:
        print('CANNOT SCORE', why)
        return 2
    print(f'D={args.distance:g}: {n_in}/{n} in bin by true pose, need {args.need}: '
          + ('PASS' if verdict else 'FAIL'))
    return 0 if verdict else 1


if __name__ == '__main__':
    sys.exit(main())
