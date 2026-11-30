#!/usr/bin/env python3
"""Check vision-policy demo episodes before training on them. Offline, numpy only.

Idea taken from the UR3 demo linter, rewritten for this repo's episodes. One .npz per episode:
    t (N,)        control-step times in seconds
    state (N, D)  joint positions
    action (N, A) commands
    frame_t (K,)  optional, camera frame times in seconds
    success       optional, 1 if the cube-judged episode succeeded

Flags (thresholds are fixed constants, set before any real data was read):
    NAN         a non-finite value in any array
    SHORT       fewer than MIN_STEPS steps
    TIME_ORDER  repeated or backward timestamps (control or camera)
    TIME_GAP    an interval above GAP_FACTOR times the median interval
    IDLE        action magnitude under IDLE_ACTION for more than IDLE_FRAC of the steps, or for
                IDLE_EDGE_STEPS at the start or end
    NO_FRAMES   camera frames missing, or fewer than FRAME_MIN_RATIO of the steps
    FAILED      success is 0; a missing `success` skips this check and says so
    MALFORMED   an array is not numeric, t/state/action differ in length, or success is not a
                single finite number; the episode is flagged, never passed and never a crash
Exit 0 clean, 1 any flag, 2 nothing readable.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

MIN_STEPS = 50
GAP_FACTOR = 3.0
IDLE_ACTION = 1e-3
IDLE_FRAC = 0.5
IDLE_EDGE_STEPS = 40
FRAME_MIN_RATIO = 0.5


def _times(t, flags, label):
    t = np.asarray(t, dtype=float)
    dt = np.diff(t)
    if np.any(dt <= 0):
        flags.append(f'TIME_ORDER {label}')
    elif len(dt) and dt.max() > GAP_FACTOR * np.median(dt):
        flags.append(f'TIME_GAP {label}')


def check(ep):
    """Return (flags, skipped) for one episode dict of arrays."""
    flags, skipped = [], []
    try:
        arrays = {k: np.asarray(v, dtype=float) for k, v in ep.items() if k in
                  ('t', 'state', 'action', 'frame_t')}
    except (TypeError, ValueError):
        return ['MALFORMED not numeric'], skipped
    if any(not np.all(np.isfinite(a)) for a in arrays.values()):
        flags.append('NAN')
        return flags, skipped
    t, act = arrays.get('t'), arrays.get('action')
    if t is None or act is None:
        return ['MISSING t or action'], skipped
    if t.ndim != 1 or len({len(t), len(arrays.get('state', t)), len(act)}) != 1:
        return ['MALFORMED lengths of t, state and action differ'], skipped
    if len(t) < MIN_STEPS:
        flags.append('SHORT')
    if len(t) == 0:
        return flags, skipped
    _times(t, flags, 'control')
    if 'frame_t' in arrays:
        _times(arrays['frame_t'], flags, 'camera')
        if len(arrays['frame_t']) < FRAME_MIN_RATIO * len(t):
            flags.append('NO_FRAMES')
    else:
        skipped.append('camera frames')
    still = np.linalg.norm(act.reshape(len(act), -1), axis=1) < IDLE_ACTION
    edge = IDLE_EDGE_STEPS
    long_enough = len(still) >= edge
    if still.mean() > IDLE_FRAC or (long_enough and (still[:edge].all() or still[-edge:].all())):
        flags.append('IDLE')
    if 'success' in ep:
        ok = np.asarray(ep['success'], dtype=float) if np.ndim(ep['success']) == 0 or \
            np.size(ep['success']) == 1 else None
        if ok is None or not np.all(np.isfinite(ok)):
            flags.append('MALFORMED success')
        elif not bool(ok.item()):
            flags.append('FAILED')
    else:
        skipped.append('success')
    return flags, skipped


def run(paths):
    files = sorted(f for p in paths for f in (glob.glob(os.path.join(p, '*.npz'))
                                              if os.path.isdir(p) else [p]))
    report, unreadable = [], []
    for f in files:
        try:
            with np.load(f) as d:
                ep = {k: d[k] for k in d.files}
        except Exception as e:  # unreadable or not an npz
            unreadable.append(f'{f}: {e}')
            continue
        flags, skipped = check(ep)
        report.append(dict(file=os.path.basename(f), flags=flags, skipped=skipped))
    return report, unreadable


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('paths', nargs='+')
    p.add_argument('--json')
    args = p.parse_args(argv)
    report, unreadable = run(args.paths)
    bad = [r for r in report if r['flags']]
    for r in bad:
        print(r['file'], ', '.join(r['flags']))
    print(f'{len(report)} episodes, {len(bad)} flagged, {len(unreadable)} unreadable')
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(dict(episodes=report, unreadable=unreadable), f, indent=1)
    return 2 if not report else (1 if bad else 0)


if __name__ == '__main__':
    sys.exit(main())
