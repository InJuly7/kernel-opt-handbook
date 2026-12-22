#!/usr/bin/env python3
"""Aggregate measured attempts, SASS and NCU metrics into a local handbook report."""
from collections import Counter
import csv
import difflib
import hashlib
import json
from pathlib import Path
import re
import subprocess

from catalog import ROOT, load, GROUPS

METRICS = {
    'smsp__inst_executed.sum': '动态 warp 指令',
    'derived__avg_thread_executed': '平均执行线程指令',
    'derived__memory_l1_wavefronts_shared_excessive': '额外 shared wavefronts',
    'derived__memory_l1_conflicts_shared_nway': 'shared 冲突统计',
    'derived__memory_l2_theoretical_sectors_global_excessive': '额外 global sectors',
    'l1tex__t_sector_hit_rate.pct': 'L1 sector hit rate (%)',
    'lts__t_sector_hit_rate.pct': 'L2 sector hit rate (%)',
    'sm__warps_active.avg.pct_of_peak_sustained_active': 'active warp (%)',
    'smsp__warps_eligible.avg.per_cycle_active': 'eligible warps / cycle',
    'smsp__issue_active.avg.per_cycle_active': 'issue / cycle',
    'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed': 'tensor pipe active (%)',
    'launch__registers_per_thread': 'registers / thread',
    'smsp__pcsamp_warps_issue_stalled_barrier': 'PC samples: barrier',
    'smsp__pcsamp_warps_issue_stalled_long_scoreboard': 'PC samples: long scoreboard',
    'smsp__pcsamp_warps_issue_stalled_short_scoreboard': 'PC samples: short scoreboard',
    'smsp__pcsamp_warps_issue_stalled_math_pipe_throttle': 'PC samples: math pipe throttle',
    'smsp__pcsamp_warps_issue_stalled_lg_throttle': 'PC samples: LG throttle',
    'smsp__pcsamp_warps_issue_stalled_wait': 'PC samples: wait',
    'smsp__pcsamp_warps_issue_stalled_warpgroup_arrive': 'PC samples: warpgroup arrive',
}


def ncu_metrics(path):
    if not path.is_file():
        return []
    with path.open() as file:
        rows = list(csv.DictReader(file))
    return [{'kernel': row['Kernel Name'], 'metrics': {k: row[k] for k in METRICS if row.get(k) not in (None, '', 'n/a', 'N/A')}}
            for row in rows if row.get('ID', '').isdigit()]


def ncu_source(path):
    """Return the most sampled SASS locations per profiled kernel."""
    if not path.is_file():
        return []
    results = []
    name = None
    columns = None
    entries = []
    def finish():
        if not entries:
            return
        origin = min(x['address'] for x in entries)
        for entry in entries:
            entry['offset'] = hex(entry.pop('address') - origin)
        dynamic = Counter()
        for entry in entries:
            opcode = re.sub(r'^@!?\w+\s+', '', entry['sass']).split()
            if opcode:
                dynamic[opcode[0]] += entry['executed']
        results.append({'kernel': name, 'dynamic_opcodes': dict(dynamic),
                        'hotspots': sorted(entries, key=lambda x: x['samples'], reverse=True)[:10]})
    with path.open() as file:
        for row in csv.reader(file):
            if not row:
                continue
            if row[0] == 'Kernel Name':
                finish()
                name = row[1]
                columns = None
                entries = []
            elif row[0] == 'Address':
                columns = row
            elif columns and row[0].startswith('0x'):
                values = dict(zip(columns, row))
                def integer(key):
                    try:
                        return int(float(values.get(key, '0').replace(',', '')))
                    except ValueError:
                        return 0
                entries.append({'address': int(row[0], 16), 'sass': values.get('Source', '').strip(),
                                'samples': integer('# Samples'),
                                'stalled_not_issued': integer('Warp Stall Sampling (Not-issued Samples)'),
                                'executed': integer('Instructions Executed')})
    finish()
    # NCU 2025.1 can emit identical source tables twice for each kernel in
    # multi-kernel reports. Respect the launch count in the raw metrics.
    raw = ncu_metrics(path.with_name(path.name.replace('.source.csv', '.metrics.csv')))
    expected = Counter(row['kernel'] for row in raw)
    counts = Counter(row['kernel'] for row in results)
    retained = []
    for kernel, count in counts.items():
        group = [row for row in results if row['kernel'] == kernel]
        launches = expected.get(kernel, count)
        if count <= launches:
            retained.extend(group)
            continue
        unique = []
        duplicates = []
        for row in group:
            if row in unique:
                duplicates.append(row)
            else:
                unique.append(row)
        if len(unique) <= launches:
            retained.extend(unique + duplicates[:launches-len(unique)])
        else:
            retained.extend(group)
    return retained


def sass_functions(path):
    if not path.is_file():
        return []
    functions = []
    for section in re.split(r'Function : ', path.read_text())[1:]:
        name, *lines = section.splitlines()
        demangled = subprocess.check_output(['c++filt', name.strip()], text=True).strip()
        instructions = []
        for line in lines:
            match = re.match(r'\s*/\*[\da-f]+\*/\s+(.+?;)\s*/\*', line, re.I)
            if match:
                instructions.append(match[1])
        opcodes = [re.sub(r'^@!?\w+\s+', '', instruction).split()[0] for instruction in instructions]
        functions.append({'kernel': demangled, 'opcodes': dict(Counter(opcodes)), 'instructions': instructions})
    return functions


def ptx_functions(path):
    if not path.is_file():
        return []
    text = path.read_text()
    functions = []
    for match in re.finditer(r'\.entry\s+([^\s(]+)\s*\(', text):
        start = text.find('{', match.end())
        if start < 0:
            continue
        depth = 1
        end = start + 1
        while end < len(text) and depth:
            depth += (text[end] == '{') - (text[end] == '}')
            end += 1
        name = subprocess.check_output(['c++filt', match[1]], text=True).strip()
        instructions = []
        for line in text[start+1:end-1].splitlines():
            line = line.split('//', 1)[0].strip()
            if line and not line.startswith(('.loc', '.file')):
                instructions.append(line)
        functions.append({'kernel': name, 'instructions': instructions})
    return functions


def normalized(name):
    name = name.split('(')[0]
    name = re.sub(r'\b(?:\w+::)+', '', name)
    name = re.sub(r'\bvoid\s+', '', name)
    name = name.replace('false', '0').replace('true', '1')
    return re.sub(r'\s+', '', name)


def match_functions(functions, rows, variant, variant_kernels=None):
    kernels = {normalized(x['kernel']) for x in rows}
    if variant_kernels:
        kernels = set(variant_kernels[variant])
    selected = [x for x in functions if normalized(x['kernel']) in kernels]
    if selected:
        return selected
    if variant == 'baseline':
        return [x for x in functions if re.search(r'\bbaseline\b|\b\w+_baseline\b|\bscalar_thread\b', x['kernel'])]
    return [x for x in functions if re.search(r'\boptimized\b|\b\w+_optimized\b|\barithmetic<.*true>', x['kernel'])]


def collect():
    reports = []
    for path in (ROOT / 'codex-output').rglob('results.json'):
        try:
            report = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if 'lessons' in report and 'created_at' in report:
            reports.append((report['created_at'], path, report))
    attempts = {}
    latest = {}
    for created, path, report in sorted(reports):
        for source in report['lessons']:
            row = source.copy()
            # Archived runs still reference the original source directory.
            # Keep dependency keys comparable across the directory rename.
            if row.get('source_dependencies'):
                row['source_dependencies'] = {
                    'kernels/' + name[len('demos/'):] if name.startswith('demos/') else name: sha
                    for name, sha in row['source_dependencies'].items()
                }
            row['created_at'] = created
            directory = path.parent / row['id']
            row['artifact_dir'] = str(directory.relative_to(ROOT))
            if row.get('compiled') and row['target'] not in ('sm_80', 'sm_90', 'sm_90a') and row.get('run_status') == 'compile-only':
                row['run_status'] = 'requires-matching-hardware'
            attempts.setdefault(row['id'], []).append(row)
            # A new no-idle run does not erase a previous measurement.
            previous = latest.get(row['id'])
            if row.get('correct') or not previous or not previous.get('correct'):
                latest[row['id']] = row.copy()
    return attempts, latest


def enrich(latest, attempts, lessons):
    by_id = {x['id']: x for x in lessons}
    for key, row in latest.items():
        lesson = by_id[key]
        if row.get('source_dependencies'):
            row['source_current'] = all((ROOT / name).is_file() and hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha
                                        for name, sha in row['source_dependencies'].items())
            row['source_current'] = row['source_current'] and row['target'] == lesson['target'] and row.get('flags', []) == lesson.get('flags', [])
        directory = ROOT / row['artifact_dir']
        # Prefer the latest paired profiling attempt for the exact source dependencies if available.
        candidates = [x for x in attempts[key] if (x.get('correct') or x.get('run_status') == 'profile-only') and x.get('baseline_profile') and x.get('optimized_profile')]
        profile = None
        for candidate in reversed(candidates):
            same = (candidate.get('source_dependencies') == row.get('source_dependencies') if row.get('source_dependencies') and candidate.get('source_dependencies')
                    else candidate['artifact_dir'] == row['artifact_dir'])
            if same:
                profile = ROOT / candidate['artifact_dir']
                if candidate.get('profile_replay_mode'):
                    row['profile_replay_mode'] = candidate['profile_replay_mode']
                break
        evidence = {}
        functions = sass_functions(directory / 'demo.sass')
        range_profile = row.get('profile_replay_mode') == 'app-range'
        variant_kernels = lesson.get('variant_kernels')
        if profile:
            row['profile_dir'] = str(profile.relative_to(ROOT))
            if range_profile:
                row['range_metrics_available'] = all(ncu_metrics(profile / (variant + '.metrics.csv')) for variant in ('baseline', 'optimized'))
                # App-range results aggregate the entire region and the exported
                # source tables may contain zero counters for unexecuted kernels.
                row['source_metrics_available'] = False
            else:
                row['source_metrics_available'] = all(ncu_source(profile / (variant + '.source.csv')) for variant in ('baseline', 'optimized'))
        for variant in ('baseline', 'optimized'):
            metrics = ncu_metrics(profile / f'{variant}.metrics.csv') if profile else []
            selected = match_functions(functions, metrics, variant, variant_kernels)
            counts = Counter()
            for function in selected:
                counts.update(function['opcodes'])
            evidence[variant] = {'metrics': metrics, 'static_opcodes': dict(counts), 'kernels': [fn['kernel'] for fn in selected],
                                 'source_hotspots': ncu_source(profile / f'{variant}.source.csv') if profile and not range_profile else []}
        row['evidence'] = evidence
        if functions:
            row['static_functions'] = [{'kernel': f['kernel'], 'opcodes': f['opcodes']} for f in functions]
        base = match_functions(functions, evidence['baseline']['metrics'], 'baseline', variant_kernels)
        opt = match_functions(functions, evidence['optimized']['metrics'], 'optimized', variant_kernels)
        def write_diff(name, before, after):
            if before and after:
                b = [line + '\n' for f in before for line in f['instructions']]
                o = [line + '\n' for f in after for line in f['instructions']]
                diff = ''.join(difflib.unified_diff(b, o, 'baseline', 'optimized', n=2))
                (directory / name).write_text(diff)
        write_diff('sass.diff', base, opt)
        ptx = ptx_functions(directory / 'demo.ptx')
        pb = match_functions(ptx, evidence['baseline']['metrics'], 'baseline', variant_kernels)
        po = match_functions(ptx, evidence['optimized']['metrics'], 'optimized', variant_kernels)
        write_diff('ptx.diff', pb, po)
        row['ptx_diff_available'] = bool(pb and po)


def row_text(row):
    if not row:
        return '未验证', '-', '-', '-'
    if row.get('correct'):
        return ('源码更新待复测' if row.get('source_current') is False else '达到预测' if row['run_status'] == 'meets-prediction' else '待分析',
                f"{row['baseline_us']:.3f}", f"{row['optimized_us']:.3f}", f"{row['speedup']:.3f}x")
    waiting = {'requires-matching-hardware': '等待匹配 GPU', 'requires-matching-topology': '等待多卡拓扑'}
    return (waiting.get(row['run_status'], row['run_status']), '-', '-', '-')


def markdown(lessons, latest, attempts):
    measured = [r for r in latest.values() if r.get('correct') and r.get('source_current') is not False]
    lines = ['# H20 实验结果', '', f"正确性通过并实测 {len(measured)} 个实验，其中 {sum(r['run_status']=='meets-prediction' for r in measured)} 个达到预测。",
             '耗时来自 CUDA Event 的独立 A/B 测量，NCU 指标来自单独的 profiling run。',
             '指标、SASS 指令与全部迭代保存在 [结构化结果](experiments.json)，[交互报告](report.html) 可查看细节。', '',
             '| 实验 | 预测 | Baseline (μs) | Optimized (μs) | 加速 | 状态 | NCU | 次数 |', '|---|---:|---:|---:|---:|---|---|---:|']
    for x in lessons:
        if not x.get('path'):
            continue
        row = latest.get(x['id'], {})
        status, base, opt, speed = row_text(row)
        ncu = '✓' if row.get('profile_dir') else '-'
        lines.append(f"| [{x['id']}](../{x['path']}) | {x['expected_speedup']:.2f}x | {base} | {opt} | {speed} | {status} | {ncu} | {len(attempts.get(x['id'], []))} |")
    (ROOT / 'results' / 'SUMMARY.md').write_text('\n'.join(lines)+'\n')


def dashboard(lessons, latest, attempts):
    payload = [{'lesson': x, 'result': latest.get(x['id'], {}), 'attempts': attempts.get(x['id'], [])} for x in lessons if x.get('path')]
    data = json.dumps(payload, ensure_ascii=False).replace('</', '<\\/')
    labels = json.dumps(METRICS, ensure_ascii=False)
    groups = json.dumps(GROUPS, ensure_ascii=False)
    template = (ROOT / 'tools' / 'report_template.html').read_text()
    result = template.replace('/*__DATA__*/[]', data).replace('/*__METRICS__*/{}', labels).replace('/*__GROUPS__*/{}', groups)
    (ROOT / 'results' / 'report.html').write_text(result)


def main():
    lessons, _ = load()
    attempts, latest = collect()
    enrich(latest, attempts, lessons)
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results' / 'experiments.json').write_text(json.dumps({'latest': latest, 'attempts': attempts}, ensure_ascii=False, indent=2)+'\n')
    markdown(lessons, latest, attempts)
    dashboard(lessons, latest, attempts)
    print(f'{len(latest)} experiments with evidence')


if __name__ == '__main__':
    main()
