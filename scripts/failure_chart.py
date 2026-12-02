#!/usr/bin/env python3
"""Stacked bar chart of the failure groups per run and distance. Offline, matplotlib only.

    failure_chart.py out.png label=results.jsonl [label=results.jsonl ...]

Groups come from failure_sort.classify, so the chart and the table always agree.
"""
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('failure_sort', os.path.join(_HERE, 'failure_sort.py'))
fs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fs)

# fixed colours, one per group, readable in print
COLOURS = {'IN_BIN': '#2a9d8f', 'NOT_PICKED_STALL': '#e76f51', 'NOT_PICKED_EARLY': '#f4a261',
           'DROPPED_AFTER_PICK': '#8d99ae', 'RELEASED_OFF_TARGET': '#6d597a',
           'RELEASED_NOT_FLAT': '#e9c46a'}


def bars(runs):
    """[(label, {group: count})] with one bar per (run label, distance)."""
    out = []
    for label, records in runs:
        for dist, d in sorted(fs.sort_records(records).items()):
            out.append((f'{label}\nD={dist:g}', {g: len(s) for g, s in d['groups'].items()}))
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2 or any('=' not in a for a in argv[1:]):
        print(__doc__, file=sys.stderr)
        return 2
    runs = []
    for arg in argv[1:]:
        label, path = arg.split('=', 1)
        try:
            records, _ = fs.load(path)
        except OSError as e:
            print(f'cannot read {path}: {e}', file=sys.stderr)
            continue
        if records:
            runs.append((label, records))
    if not runs:
        print('no readable records', file=sys.stderr)
        return 2
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = bars(runs)
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(data)), 4.2))
    bottom = [0] * len(data)
    for g in fs.GROUPS:
        vals = [d[g] for _, d in data]
        ax.bar(range(len(data)), vals, bottom=bottom, color=COLOURS[g], label=g, width=0.7)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xticks(range(len(data)))
    ax.set_xticklabels([n for n, _ in data], fontsize=7)
    ax.set_ylabel('episodes (20 per bar)')
    ax.legend(fontsize=7, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    fig.savefig(argv[0], dpi=130)
    return 0


if __name__ == '__main__':
    sys.exit(main())
