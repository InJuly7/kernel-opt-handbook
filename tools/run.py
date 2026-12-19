#!/usr/bin/env python3
"""Compile, benchmark, or profile independent CUDA experiments."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def load():
    return json.loads((ROOT / 'curriculum.json').read_text())['lessons']


def execute(command, path, timeout=180):
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        stdout = error.stdout or b''
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors='replace')
        stdout += f'\nTIMEOUT after {timeout} seconds\n'
        path.write_text(stdout)
        return 124, stdout
    path.write_text(result.stdout)
    return result.returncode, result.stdout


def devices():
    query = ['nvidia-smi', '--query-gpu=index,uuid,name,compute_cap,memory.used,utilization.gpu', '--format=csv,noheader,nounits']
    lines = subprocess.check_output(query, text=True).splitlines()
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
    busy = {row.split(',')[0].strip() for row in apps.splitlines() if ',' in row}
    result = []
    for row in lines:
        index, uuid, name, cc, memory, utilization = map(str.strip, row.split(','))
        result.append(dict(index=index, uuid=uuid, device=name, compute_capability=cc,
                           idle=uuid not in busy and int(memory) < 128 and int(utilization) == 0))
    return result


def matches_target(gpu, target):
    # Architecture-specific PTX and cubins must run on their corresponding GPU.
    # Avoid silently JIT-compiling generic code for another architecture in a performance study.
    architecture = target.removeprefix('sm_').removesuffix('a')
    return gpu['compute_capability'].replace('.', '') == architecture


def wait_for_idle_gpus(target, count=1, attempts=4, expected_uuids=None):
    for attempt in range(attempts):
        matching = [gpu for gpu in devices() if matches_target(gpu, target)]
        if expected_uuids is not None:
            matching = [gpu for gpu in matching if gpu['uuid'] in expected_uuids]
        if len(matching) < count:
            return None
        idle = [gpu for gpu in matching if gpu['idle']]
        if len(idle) >= count:
            return idle[:count]
        if attempt + 1 < attempts:
            time.sleep(1)
    return None


def source_dependencies(path):
    import re
    seen = {}
    def visit(file):
        relative = str(file.relative_to(ROOT))
        if relative in seen:
            return
        raw = file.read_bytes()
        seen[relative] = hashlib.sha256(raw).hexdigest()
        for name in re.findall(r'^\s*#include\s+"([^"\n]+)"', raw.decode(), re.M):
            dependency = file.parent / name
            if not dependency.is_file():
                dependency = ROOT / 'include' / name
            if dependency.is_file():
                visit(dependency)
    visit(path)
    return seen


def compile_lesson(lesson, output, nvcc):
    path = ROOT / lesson['path']
    directory = output / lesson['id']
    directory.mkdir(parents=True, exist_ok=True)
    executable = directory / 'demo'
    target = lesson['target']
    common = [nvcc, '-std=c++17', '-O3', '-lineinfo', '-arch=' + target, '-I' + str(ROOT / 'include'), str(path)]
    flags = lesson.get('flags', [])
    code, _ = execute(common + flags + ['-Xptxas=-v', '-o', str(executable)], directory / 'compile.log')
    state = {'id': lesson['id'], 'target': target, 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
             'source_dependencies': source_dependencies(path), 'flags': flags,
             'compiled': code == 0, 'prediction': lesson['prediction'], 'expected_speedup': lesson['expected_speedup']}
    if lesson.get('required_gpus', 1) > 1:
        state['required_gpus'] = lesson['required_gpus']
    if code == 0:
        code_ptx, _ = execute(common + flags + ['-ptx', '-o', str(directory / 'demo.ptx')], directory / 'ptx.log')
        code_sass, _ = execute(['cuobjdump', '--dump-sass', str(executable)], directory / 'demo.sass')
        execute(['cuobjdump', '--dump-resource-usage', str(executable)], directory / 'resources.txt')
        state['ptx'] = code_ptx == 0
        state['sass'] = code_sass == 0
    return state


def benchmark_lesson(lesson, state, directory, args, gpus):
    if not state['compiled']:
        state['run_status'] = 'compile-failed'
        return
    executable = directory / 'demo'
    state['device'] = gpus[0]['device']
    state['gpu_uuid'] = gpus[0]['uuid']
    state['compute_capability'] = gpus[0]['compute_capability']
    if len(gpus) > 1:
        state['gpu_uuids'] = [gpu['uuid'] for gpu in gpus]
        state['device'] = f"{len(gpus)} × {gpus[0]['device']}"
    if args.profile_only:
        state['run_status'] = 'profile-only'
    else:
        code, stdout = execute([str(executable), '--repeats', str(args.repeats), '--samples', str(args.samples)], directory / 'run.log')
        results = [json.loads(line.removeprefix('RESULT ')) for line in stdout.splitlines() if line.startswith('RESULT ')]
        if code or len(results) != 1:
            state['run_status'] = 'run-failed'
            return
        result = results[0]
        state.update(result)
        state['run_status'] = 'meets-prediction' if result['speedup'] >= lesson['expected_speedup'] else 'needs-analysis'
    if args.profile or args.profile_only:
        for variant in ('baseline', 'optimized'):
            available = wait_for_idle_gpus(lesson['target'], len(gpus),
                                           expected_uuids={gpu['uuid'] for gpu in gpus})
            if available is None:
                state[f'{variant}_profile'] = False
                continue
            prefix = directory / variant
            command = ['ncu', '--target-processes', 'all', '--section', 'SourceCounters', '--section', 'SchedulerStats',
                       '--section', 'MemoryWorkloadAnalysis', '--section', 'LaunchStats', '--section', 'SpeedOfLight',
                       '--import-source', 'yes', '--force-overwrite', '-o', str(prefix), str(executable), '--profile', variant]
            if lesson.get('profile_kernel_regex'):
                command[1:1] = ['--kernel-name', 'regex:' + lesson['profile_kernel_regex']]
            profile_status, _ = execute(command, directory / f'{variant}.profile.log', timeout=300)
            state[f'{variant}_profile'] = profile_status == 0 and prefix.with_suffix('.ncu-rep').exists()
            if state[f'{variant}_profile']:
                execute(['ncu', '--import', str(prefix.with_suffix('.ncu-rep')), '--page', 'raw', '--csv'], directory / f'{variant}.metrics.csv')
                execute(['ncu', '--import', str(prefix.with_suffix('.ncu-rep')), '--page', 'source', '--print-source', 'sass', '--csv'], directory / f'{variant}.source.csv')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--id', action='append', default=[])
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--nvcc', default='nvcc')
    parser.add_argument('--jobs', type=int, default=3)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--profile-only', action='store_true')
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--samples', type=int, default=7)
    args = parser.parse_args()
    if args.profile or args.profile_only:
        args.run = True
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    output = (args.output_dir or ROOT / "codex-output" / "verification" / ("run-" + stamp)).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lessons = [x for x in load() if x.get('path') and (not args.id or x['id'] in args.id)]
    if not lessons:
        raise SystemExit('no matching implemented lessons')
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        states = list(executor.map(lambda x: compile_lesson(x, output, args.nvcc), lessons))
    used_gpus = {}
    for lesson, state in zip(lessons, states):
        if not args.run:
            state['run_status'] = 'compile-only'
        elif not state['compiled']:
            state['run_status'] = 'compile-failed'
        elif not any(matches_target(gpu, lesson['target']) for gpu in devices()):
            state['run_status'] = 'requires-matching-hardware'
        elif sum(matches_target(gpu, lesson['target']) for gpu in devices()) < lesson.get('required_gpus', 1):
            state['run_status'] = 'requires-matching-topology'
        else:
            gpus = wait_for_idle_gpus(lesson['target'], lesson.get('required_gpus', 1))
            if gpus is None:
                state['run_status'] = 'no-idle-gpu'
            else:
                for gpu in gpus:
                    used_gpus[gpu['uuid']] = gpu
                os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(gpu['uuid'] for gpu in gpus)
                benchmark_lesson(lesson, state, output / lesson['id'], args, gpus)
        print(lesson['id'], 'compiled' if state['compiled'] else 'COMPILE FAILED', state['run_status'], flush=True)
    report = {'created_at': datetime.now(timezone.utc).isoformat(), 'gpus': list(used_gpus.values()), 'lessons': states}
    (output / 'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    if any(not x['compiled'] or x['run_status'] == 'run-failed' for x in states):
        sys.exit(1)


if __name__ == '__main__':
    main()
