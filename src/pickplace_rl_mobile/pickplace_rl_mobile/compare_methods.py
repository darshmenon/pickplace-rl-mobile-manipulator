#!/usr/bin/env python3
"""Modular head-to-head comparison of WBC / BC / DAgger / residual / HiRe / RLPD slots.

  cd src/pickplace_rl_mobile
  python3 -m pickplace_rl_mobile.compare_methods --list
  python3 -m pickplace_rl_mobile.compare_methods --suite cube-smoke --seeds 5
  python3 -m pickplace_rl_mobile.compare_methods --suite cube-dr --seeds 20 --seed-start 9000
  python3 -m pickplace_rl_mobile.compare_methods --method wbc,cube_clone,cube_dagger \\
      --cube-success --seeds 50 --seed-start 9000 --out docs/compare_cube.json

Axes (orthogonal):
  success rule  --cube-success (default) | --soft-success
  physics       --domain-rand | fixed starts

Methods that are not ready (missing zip) are skipped and listed, not failed.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import torch
import torch._dynamo  # noqa: F401

from pickplace_rl_mobile.methods import get_method, list_methods
from pickplace_rl_mobile.methods.base import EvalConfig
from pickplace_rl_mobile.methods.eval_harness import score_method
from pickplace_rl_mobile.pickplace_env_base import add_success_rule_args

# Named suites: method names + default axis hints (CLI flags still win).
SUITES = {
    'cube-smoke': {
        'methods': ['wbc', 'cube_clone', 'cube_dagger'],
        'cube_success': True, 'domain_rand': False,
        'doc': 'cube-judged, fixed physics, short smoke',
    },
    'cube-dr': {
        'methods': ['wbc', 'cube_clone', 'cube_dagger', 'dr_dagger'],
        'cube_success': True, 'domain_rand': True,
        'doc': 'cube-judged under domain randomisation (the hard axis)',
    },
    'soft': {
        'methods': ['wbc', 'soft_clone', 'soft_dagger', 'soft_dag4'],
        'cube_success': False, 'domain_rand': False,
        'doc': 'legacy soft gripper metric, fixed physics',
    },
    'soft-dr': {
        'methods': ['wbc', 'soft_clone', 'soft_dagger', 'dr_dagger'],
        'cube_success': False, 'domain_rand': True,
        'doc': 'soft metric under domain randomisation',
    },
    'residual': {
        'methods': ['soft_clone', 'residual', 'hire', 'rlpd'],
        'cube_success': False, 'domain_rand': False,
        'doc': 'fine-tune slots (hire/rlpd skip until checkpoints exist)',
    },
    'all-ready': {
        'methods': ['wbc', 'soft_clone', 'soft_dagger', 'soft_dag4',
                    'cube_clone', 'cube_dagger', 'dr_dagger', 'residual', 'hire', 'rlpd'],
        'cube_success': True, 'domain_rand': False,
        'doc': 'every registered method; skip missing; cube axis',
    },
}


def _parse_methods(raw: str):
    return [m.strip() for m in raw.split(',') if m.strip()]


def _table(summaries):
    lines = [
        '| Method | Axis | Success | Rate | Mean steps (ok) | Top failure phase |',
        '|---|---|---|---|---|---|',
    ]
    for s in summaries:
        top = ''
        if s.failures_by_phase:
            top = max(s.failures_by_phase.items(), key=lambda kv: kv[1])
            top = f'{top[0]} ({top[1]})'
        steps = f'{s.mean_steps_ok:.0f}' if s.success else '-'
        note = f' · {s.note}' if s.note else ''
        lines.append(
            f'| {s.method}{note} | {s.axis} | {s.success}/{s.n} | {s.rate:.3f} | '
            f'{steps} | {top} |')
    return '\n'.join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--list', action='store_true', help='list registered methods and suites')
    p.add_argument('--suite', choices=sorted(SUITES), default=None,
                   help='named method set + axis defaults')
    p.add_argument('--method', default=None,
                   help='comma-separated method names (overrides suite methods)')
    p.add_argument('--seeds', type=int, default=10)
    p.add_argument('--seed-start', type=int, default=9000)
    p.add_argument('--max-steps', type=int, default=400)
    p.add_argument('--domain-rand', action='store_true',
                   help='enable MuJoCo domain randomisation for every method')
    p.add_argument('--fixed', action='store_true',
                   help='force domain_rand off (overrides suite default)')
    add_success_rule_args(p)
    p.add_argument('--zip', default=None, help='for --method zip: policy zip')
    p.add_argument('--demos', default=None, help='stats/demos npz for zip/clone loaders')
    p.add_argument('--clone', default=None, help='base clone zip for residual/hire')
    p.add_argument('--out', default=None, help='write JSON summary (+ .csv per-seed)')
    p.add_argument('--skip-missing', action='store_true', default=True,
                   help='skip methods whose checkpoints are absent (default)')
    p.add_argument('--require-all', action='store_true',
                   help='fail if any selected method is missing')
    args = p.parse_args(argv)

    if args.list:
        print('Methods:')
        for row in list_methods():
            inst = get_method(row['name'])
            status = 'ready' if inst.ready() else f'skip ({inst.missing()})'
            print(f"  {row['name']:14} kind={row['kind']:8} "
                  f"trainable={row['trainable']}  {status}")
            print(f"                 {row['doc']}")
        print('\nSuites:')
        for name, spec in sorted(SUITES.items()):
            print(f"  {name:12} {spec['doc']}")
            print(f"               methods={','.join(spec['methods'])}")
        return 0

    suite = SUITES.get(args.suite) if args.suite else None
    names = _parse_methods(args.method) if args.method else (
        list(suite['methods']) if suite else ['wbc', 'cube_clone', 'cube_dagger'])

    cube_success = args.cube_success
    if suite and args.method is None and args.suite:
        # suite suggests axis only when user did not force soft via exclusive group default
        if 'cube_success' in suite and '--soft-success' not in (argv or sys.argv):
            cube_success = suite['cube_success']
        # soft suite must flip off cube even though CLI default is True
        soft_suite = args.suite in ('soft', 'soft-dr', 'residual')
        if soft_suite and '--cube-success' not in (argv or sys.argv):
            cube_success = suite['cube_success']

    domain_rand = args.domain_rand
    if suite and not args.domain_rand and not args.fixed:
        domain_rand = bool(suite.get('domain_rand', False))
    if args.fixed:
        domain_rand = False

    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    cfg = EvalConfig(seeds=seeds, max_steps=args.max_steps,
                     cube_success=cube_success, domain_rand=domain_rand)

    kwargs = {}
    if args.zip:
        kwargs['zip_path'] = args.zip
    if args.demos:
        kwargs['demos_path'] = args.demos
    if args.clone:
        kwargs['clone_path'] = args.clone

    summaries, all_rows, skipped = [], [], []
    for name in names:
        method = get_method(name, **kwargs) if kwargs else get_method(name)
        if not method.ready():
            msg = method.missing()
            skipped.append((name, msg))
            print(f'skip {name}: {msg}', flush=True)
            if args.require_all:
                return 1
            continue
        print(f'run {name} on {cfg.axis_tag()} seeds {seeds[0]}..{seeds[-1]}', flush=True)
        summary, rows = score_method(method, cfg)
        summaries.append(summary)
        all_rows.extend(rows)
        print(f'  -> {summary.success}/{summary.n} = {summary.rate:.3f}', flush=True)

    print()
    print(_table(summaries))
    if skipped:
        print('\nSkipped:', ', '.join(f'{n} ({m})' for n, m in skipped))

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or '.', exist_ok=True)
        payload = dict(
            config=dict(seeds=seeds, cube_success=cube_success, domain_rand=domain_rand,
                        axis=cfg.axis_tag(), suite=args.suite, methods=names),
            summaries=[s.as_dict() for s in summaries],
            skipped=[{'method': n, 'reason': m} for n, m in skipped],
            rows=[r.as_dict() for r in all_rows],
        )
        with open(args.out, 'w') as f:
            json.dump(payload, f, indent=2)
        csv_path = os.path.splitext(args.out)[0] + '.csv'
        with open(csv_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['method', 'axis', 'seed', 'ok', 'phase',
                                              'steps', 'timeout'])
            w.writeheader()
            for r in all_rows:
                w.writerow(r.as_dict())
        print(f'wrote {args.out} and {csv_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
