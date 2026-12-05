#!/usr/bin/env python3
"""Queue a hashed-rule run through the gate, refusing the mistakes that cost runs so far.

    runrule.py check  RUN_DIR --seeds 700-719
    runrule.py queue  RUN_DIR --name NAME --seeds 700-719 --minutes 40 [--after JOB]
    runrule.py status NAME [NAME ...]

RUN_DIR holds the rule (RULE.md, or PASS_RULE.md) with its sha256 file, and run.sh. `check` and
`queue` refuse when the rule changed since it was hashed, run.sh is missing, or the seeds overlap
a range already spent (USED_SEEDS.txt, one `name first-last` per line): no second try on a seed.
`queue` records the seeds as spent, then starts gate_run.sh detached (setsid) so it survives the
shell that launched it, optionally after another job's `done` line in the queue log. `status`
says, for each name, the last queue log line and whether a process for it is alive, which is how
a silently dead waiter shows up.

Exit 0 ok, 1 refused or a job not alive, 2 bad arguments.
"""
import argparse
import hashlib
import os
import subprocess
import sys

BASE = '/home/asimov/pickplace-reach-run'
USED = os.path.join(BASE, 'USED_SEEDS.txt')
QUEUE_LOG = '/home/asimov/overnight/queue.log'
GATE = '/home/asimov/overnight/gate_run.sh'
RULE_NAMES = ('RULE.md', 'PASS_RULE.md')
HASH_NAMES = ('RULE.sha256', 'PASS_RULE.sha256', 'PASS_RULE.md.sha')


def parse_seeds(text):
    """(first, last) from '700-719' or a single seed."""
    a, _, b = text.partition('-')
    lo, hi = int(a), int(b or a)
    if hi < lo:
        raise ValueError(f'seed range {text} runs backwards')
    return lo, hi


def read_used(path=USED):
    """[(name, first, last)] from the used seeds file; a missing file is empty."""
    out = []
    try:
        with open(path) as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2 and not line.startswith('#'):
                    out.append((parts[0], *parse_seeds(parts[1])))
    except OSError:
        pass
    return out


def overlaps(rng, used):
    """The used entries that share a seed with rng."""
    lo, hi = rng
    return [u for u in used if u[1] <= hi and lo <= u[2]]


def problems(run_dir, rng, used):
    """Reasons this run must not be queued, empty when it may."""
    out = []
    rules = [n for n in RULE_NAMES if os.path.exists(os.path.join(run_dir, n))]
    hashes = [n for n in HASH_NAMES if os.path.exists(os.path.join(run_dir, n))]
    if not rules or not hashes:
        out.append('no rule file or no hash file in the run folder')
    else:
        try:
            want = open(os.path.join(run_dir, hashes[0])).read().split()[0]
            with open(os.path.join(run_dir, rules[0]), 'rb') as f:
                got = hashlib.sha256(f.read()).hexdigest()
            if want != got:
                out.append(f'{rules[0]} changed after it was hashed')
        except (OSError, IndexError) as e:
            out.append(f'cannot check the rule hash: {e}')
    if not os.path.exists(os.path.join(run_dir, 'run.sh')):
        out.append('run.sh is missing')
    for name, lo, hi in overlaps(rng, used):
        out.append(f'seeds overlap {name} {lo}-{hi}, no second try on a used seed')
    return out


def gate_command(name, minutes, run_dir, after=None):
    """The argv that queues the run, with an optional wait for another job to finish."""
    gate = f'{GATE} {name} light {int(minutes)} -- bash {os.path.join(run_dir, "run.sh")}'
    if after:
        wait = f'until grep -q "{after} done" {QUEUE_LOG}; do sleep 30; done; '
        return ['setsid', 'nohup', 'bash', '-c', wait + gate]
    return ['setsid', 'nohup', 'bash', '-c', gate]


def last_line(name, log=QUEUE_LOG):
    """Last queue log line that names the job, or None."""
    found = None
    try:
        with open(log) as f:
            for line in f:
                if f' {name} ' in line or line.rstrip().endswith(f' {name}'):
                    found = line.rstrip()
    except OSError:
        pass
    return found


def alive(name):
    """True when a process for this job name is running."""
    r = subprocess.run(['pgrep', '-f', f'{name} light|{name} done'], capture_output=True)
    return r.returncode == 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    for c in ('check', 'queue'):
        s = sub.add_parser(c)
        s.add_argument('run_dir')
        s.add_argument('--seeds', required=True)
        if c == 'queue':
            s.add_argument('--name', required=True)
            s.add_argument('--minutes', type=int, required=True)
            s.add_argument('--after')
    st = sub.add_parser('status')
    st.add_argument('names', nargs='+')
    args = p.parse_args(argv)
    if args.cmd == 'status':
        bad = 0
        for n in args.names:
            line = last_line(n)
            done = bool(line and ' done' in line)
            live = alive(n)
            print(f'{n}: {line or "not in the queue log"} | process {"alive" if live else "none"}')
            bad += 0 if (done or live) else 1
        return 1 if bad else 0
    try:
        rng = parse_seeds(args.seeds)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    bad = problems(args.run_dir, rng, read_used())
    for b in bad:
        print('REFUSED', b)
    if bad:
        return 1
    if args.cmd == 'check':
        print('ok: rule hash matches, run.sh present, seeds unused')
        return 0
    with open(USED, 'a') as f:
        f.write(f'{args.name} {rng[0]}-{rng[1]}\n')
    subprocess.Popen(gate_command(args.name, args.minutes, args.run_dir, args.after),
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     stdin=subprocess.DEVNULL, start_new_session=True)
    print(f'queued {args.name}, seeds {rng[0]}-{rng[1]} recorded as spent')
    return 0


if __name__ == '__main__':
    sys.exit(main())
