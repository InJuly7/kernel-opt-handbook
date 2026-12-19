#!/usr/bin/env python3
"""Stage a snapshot in song-ncu, compile/run it, and download experiment artifacts."""
import argparse
from datetime import datetime, timezone
import io
import gzip
from pathlib import Path
import re
import shlex
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def remote(host, container, args, **kwargs):
    command = shlex.join(['docker', 'exec', '-i', container, *args])
    return subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', host, command], **kwargs)


def source_archive():
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w') as archive:
        for name in ('include', 'demos', 'tools/run.py', 'curriculum.json'):
            archive.add(ROOT / name, arcname=name)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='h20')
    parser.add_argument('--container', default='song-ncu')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--id', action='append', default=[])
    parser.add_argument('--jobs', type=int, default=3)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--profile-only', action='store_true')
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--samples', type=int, default=7)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    output = (args.output_dir or ROOT / "codex-output" / "h20" / ("run-" + stamp)).resolve()
    print(f"Artifacts: {output}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    def call(arguments, **kwargs):
        return remote(args.host, args.container, arguments, **kwargs)
    result = call(['mktemp', '-d', '/tmp/kernel-opt-handbook.XXXXXXXX'], capture_output=True, text=True, check=True)
    directory = result.stdout.strip()
    if not re.fullmatch(r'/tmp/kernel-opt-handbook\.[a-zA-Z0-9]+', directory):
        raise ValueError(f'unexpected remote directory: {directory}')
    try:
        snapshot = source_archive()
        (output / 'source.tar.gz').write_bytes(gzip.compress(snapshot))
        call(['tar', '-xf', '-', '-C', directory], input=snapshot, check=True)
        command = ['python3', directory + '/tools/run.py', '--output-dir', directory + '/output', '--jobs', str(args.jobs),
                   '--repeats', str(args.repeats), '--samples', str(args.samples)]
        if args.run:
            command.append('--run')
        if args.profile:
            command.append('--profile')
        if args.profile_only:
            command.append('--profile-only')
        for key in args.id:
            command.extend(['--id', key])
        result = call(command)
        archive = call(['sh', '-c', 'cd "$1/output" && find . -type f ! -name demo -print0 | tar --null -T - -cf -', 'sh', directory], capture_output=True, check=True)
        with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
            for member in tar.getmembers():
                path = Path(member.name)
                if member.isfile() and not path.is_absolute() and '..' not in path.parts:
                    destination = output / path
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(tar.extractfile(member).read())
        if result.returncode:
            raise SystemExit(result.returncode)
    finally:
        call(['rm', '-rf', '--', directory], check=True)


if __name__ == '__main__':
    main()
