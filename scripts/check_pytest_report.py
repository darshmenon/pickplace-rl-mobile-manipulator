#!/usr/bin/env python3
"""Fail when a pytest run was quietly small. Reads the junit xml that pytest writes.

pytest exits 0 when a whole module is skipped (a module level importorskip) or when fewer tests
ran than expected, so a missing package can hide a whole suite. This turns that into a failure:

    python3 -m pytest --junitxml=junit.xml test ...
    python3 scripts/check_pytest_report.py junit.xml --min-tests 100 --max-skipped 12

Exit 0 when the run is big enough, 1 when there are too few tests, too many skips, any failure or
error, or no tests at all, 2 when the report cannot be read.
"""
import argparse
import sys
import xml.etree.ElementTree as ET


def read_counts(path):
    """(tests, failures, errors, skipped) summed over every testsuite in the junit file."""
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == 'testsuite' else list(root.iter('testsuite'))
    totals = [0, 0, 0, 0]
    for s in suites:
        for i, key in enumerate(('tests', 'failures', 'errors', 'skipped')):
            totals[i] += int(s.get(key, 0))
    return tuple(totals)


def problems(counts, min_tests, max_skipped):
    """List of reasons the run is not acceptable, empty when it is."""
    tests, failures, errors, skipped = counts
    out = []
    if tests == 0:
        out.append('no tests ran')
    if tests < min_tests:
        out.append(f'only {tests} tests ran, expected at least {min_tests}')
    if skipped > max_skipped:
        out.append(f'{skipped} tests skipped, allowed {max_skipped}')
    if failures or errors:
        out.append(f'{failures} failures and {errors} errors')
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('report', help='junit xml from pytest --junitxml')
    p.add_argument('--min-tests', type=int, default=1)
    p.add_argument('--max-skipped', type=int, default=0)
    args = p.parse_args(argv)
    try:
        counts = read_counts(args.report)
    except (OSError, ET.ParseError, ValueError) as e:
        print(f'cannot read {args.report}: {e}', file=sys.stderr)
        return 2
    bad = problems(counts, args.min_tests, args.max_skipped)
    print('tests=%d failures=%d errors=%d skipped=%d' % counts)
    for b in bad:
        print('FAIL', b)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
