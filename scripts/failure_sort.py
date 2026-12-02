#!/usr/bin/env python3
"""Sort the failed level 1 episodes in a results.jsonl into causes. Offline, stdlib only.

Reads the records written by `mobile_task --check level1` and puts every episode in exactly one
group, by distance. `in_bin` in the record is the judge, this script never re-judges it.

    IN_BIN               in_bin is true
    NOT_PICKED_STALL     never picked, ran to the step limit (the hover stall)
    NOT_PICKED_EARLY     never picked, ended before the step limit
    DROPPED_AFTER_PICK   picked, never released
    RELEASED_OFF_TARGET  released, cube end outside the bin footprint
    RELEASED_NOT_FLAT    released, cube end over the bin but not resting flat on the floor

Also counted: env_success and in_bin disagreeing (which way), and episodes where the base was
commanded to roll but did not move for NO_MOVE_STEPS steps (`cmd_no_move_steps`, new records only). The constants below mirror mobile_task.py and
are fixed here, not tuned to any data. Exit 0, or 2 when no record could be read.
"""
import argparse
import json
import sys

BIN_HALF = 0.08
REST_Z = 0.1325
FLAT_TOL = 0.004
BIN_Y = 0.18
BIN_X0 = 0.6
MAX_STEPS = 600
NO_MOVE_STEPS = 50       # steps commanded to roll without moving that count as a stall
GROUPS = ('IN_BIN', 'NOT_PICKED_STALL', 'NOT_PICKED_EARLY', 'DROPPED_AFTER_PICK',
          'RELEASED_OFF_TARGET', 'RELEASED_NOT_FLAT')


def classify(rec):
    """Return the group name for one episode record."""
    if rec.get('in_bin'):
        return 'IN_BIN'
    if not rec.get('picked'):
        return 'NOT_PICKED_STALL' if rec.get('steps', 0) >= MAX_STEPS else 'NOT_PICKED_EARLY'
    if not rec.get('released'):
        return 'DROPPED_AFTER_PICK'
    end = rec.get('cube_end')
    if not end or len(end) != 3:
        return 'RELEASED_OFF_TARGET'
    cx = BIN_X0 + float(rec.get('distance', 0.0))
    over = abs(end[0] - cx) <= BIN_HALF and abs(end[1] - BIN_Y) <= BIN_HALF
    if not over:
        return 'RELEASED_OFF_TARGET'
    return 'RELEASED_NOT_FLAT' if abs(end[2] - REST_Z) > FLAT_TOL else 'RELEASED_OFF_TARGET'


def sort_records(records):
    """{distance: {'n', 'groups': {name: [seeds]}, 'disagree': count}}."""
    out = {}
    for rec in records:
        d = out.setdefault(rec.get('distance', 0.0), {
            'n': 0, 'groups': {g: [] for g in GROUPS}, 'disagree': 0,
            'flag_only': [], 'judge_only': [], 'cmd_no_move': []})
        d['n'] += 1
        if rec.get('cmd_no_move_steps', 0) >= NO_MOVE_STEPS:
            d['cmd_no_move'].append(rec.get('seed'))
        d['groups'][classify(rec)].append(rec.get('seed'))
        flag, judge = bool(rec.get('env_success')), bool(rec.get('in_bin'))
        if flag != judge:
            d['disagree'] += 1
            d['flag_only' if flag else 'judge_only'].append(rec.get('seed'))
    return out


def load(path):
    """Records from a jsonl file, skipping blank and unreadable lines."""
    records, bad = [], 0
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if isinstance(rec, dict) and 'seed' in rec:
                records.append(rec)
            else:
                bad += 1
    return records, bad


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('results', nargs='+', help='results.jsonl files')
    p.add_argument('--seeds', action='store_true', help='list the seeds in each group')
    args = p.parse_args(argv)
    records = []
    for path in args.results:
        try:
            got, bad = load(path)
        except OSError as e:
            print(f'cannot read {path}: {e}', file=sys.stderr)
            continue
        if bad:
            print(f'{path}: skipped {bad} unreadable line(s)', file=sys.stderr)
        records += got
    if not records:
        print('no readable records', file=sys.stderr)
        return 2
    for dist, d in sorted(sort_records(records).items()):
        print(f'D={dist}  n={d["n"]}  env_success vs in_bin disagree={d["disagree"]}'
              f' (flag says success, judge no: {len(d["flag_only"])}, judge yes, flag no: '
              f'{len(d["judge_only"])})')
        if d['cmd_no_move']:
            print(f'  commanded to roll but not moving for {NO_MOVE_STEPS}+ steps: '
                  f'{len(d["cmd_no_move"])}' + (f' seeds {d["cmd_no_move"]}' if args.seeds else ''))
        if args.seeds and d['disagree']:
            print(f'  flag only {d["flag_only"]}  judge only {d["judge_only"]}')
        for g in GROUPS:
            seeds = d['groups'][g]
            tail = f'  seeds {seeds}' if args.seeds and seeds else ''
            print(f'  {g:20s} {len(seeds):3d}{tail}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
