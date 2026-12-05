#!/usr/bin/env python3
"""Markdown table of level 1 runs, built from the results.jsonl files. Offline, stdlib only.

    results_table.py RUN_DIR [RUN_DIR ...]

One row per run folder and distance: episodes, in bin by true pose, env success flag, picked,
and whether PASS_RULE.md still matches its hash. Every number comes from the records, none is
typed by hand, so a README table can be checked against this output. The records carry no method
or machine load; the method is in each folder's PASS_RULE.md and the load in the gate queue log,
so this table says where to look and does not guess them.
"""
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fs = _load('failure_sort')
rs = _load('rescore')


def rows(run_dir):
    """Table rows for one run folder, [] when it has no readable results."""
    path = os.path.join(run_dir, 'results.jsonl')
    try:
        records, _ = fs.load(path)
    except OSError:
        return []
    bad = rs.check_hash(run_dir)
    rule = 'rule hash ok' if bad is None else ('no hash file' if 'cannot' in bad else 'RULE CHANGED')
    out = []
    for dist in sorted({r.get('distance', 0.0) for r in records}):
        x = [r for r in records if r.get('distance', 0.0) == dist]
        out.append((os.path.basename(os.path.normpath(run_dir)), dist, len(x),
                    sum(1 for r in x if r.get('in_bin') is True),
                    sum(1 for r in x if r.get('env_success') is True),
                    sum(1 for r in x if r.get('picked') is True), rule))
    return out


def table(run_dirs):
    """The markdown text for the given run folders."""
    lines = ['| run | D | episodes | in bin (true pose) | env flag | picked | rule |',
             '|---|---|---|---|---|---|---|']
    for d in run_dirs:
        for r in rows(d):
            lines.append('| %s | %g | %d | %d | %d | %d | %s |' % r)
    return '\n'.join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    text = table(argv)
    if text.count('\n') < 2:
        print('no readable results', file=sys.stderr)
        return 2
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
