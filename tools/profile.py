#!/usr/bin/env python3
"""Profile previously verified experiments in recoverable H20 batches."""
import argparse
from datetime import datetime, timezone
import json
import subprocess
from pathlib import Path
import sys

from catalog import ROOT, load


def refresh():
    subprocess.run([sys.executable, str(ROOT / 'tools/report.py')], check=True)
    return json.loads((ROOT / 'results/experiments.json').read_text())['latest']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--base-only', action='store_true')
    parser.add_argument('--host', default='h20')
    parser.add_argument('--container', default='song-ncu')
    parser.add_argument('--passes', type=int, default=1)
    args = parser.parse_args()
    lessons, _ = load()
    if args.base_only:
        # The initial 52 strategies and 22 Pack family entries precede dtype variants.
        lessons = lessons[:74]
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')
    for attempt in range(args.passes):
        latest = refresh()
        ids = [x['id'] for x in lessons if latest.get(x['id'], {}).get('correct')
               and latest[x['id']].get('source_current') is True
               and not (latest[x['id']].get('source_metrics_available') or latest[x['id']].get('range_metrics_available'))]
        if not ids:
            break
        print(f'profiling {len(ids)} verified experiments (pass {attempt+1})', flush=True)
        for start in range(0, len(ids), args.batch_size):
            batch = ids[start:start+args.batch_size]
            destination = ROOT / 'codex-output' / 'h20' / f'profile-{stamp}-{attempt+1}-{start//args.batch_size+1:02}'
            command = [sys.executable, str(ROOT/'tools/h20.py'), '--profile-only', '--jobs', str(args.jobs), '--host', args.host, '--container', args.container, '--output-dir', str(destination)]
            for key in batch:
                command.extend(['--id', key])
            subprocess.run(command, check=False)
            refresh()
            subprocess.run([sys.executable, str(ROOT/'tools/catalog.py'), 'index'], check=True)
    latest = refresh()
    pending = [x['id'] for x in lessons if latest.get(x['id'], {}).get('correct')
               and not (latest[x['id']].get('source_metrics_available') or latest[x['id']].get('range_metrics_available'))]
    print(f'{len(pending)} verified experiments still need profiling', flush=True)
    if pending:
        print(' '.join(pending))


if __name__ == '__main__':
    main()
