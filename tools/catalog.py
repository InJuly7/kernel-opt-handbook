#!/usr/bin/env python3
"""Validate the curriculum and generate browsable learning indexes."""
import argparse
import json
from pathlib import Path
import re
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {'memory': '数据搬运与布局', 'instruction': '指令与数值计算', 'pack': 'Pack 指令族',
          'parallel': '并行分工与计算重用', 'pipeline': '流水线与调度', 'architecture': '架构专用优化'}


def load():
    lessons = json.loads((ROOT / 'curriculum.json').read_text())['lessons']
    by_id = {x['id']: x for x in lessons}
    if len(by_id) != len(lessons):
        raise ValueError('duplicate lesson IDs')
    for x in lessons:
        if x['group'] not in GROUPS or not re.fullmatch(r'[a-z0-9][a-z0-9-]+', x['id']):
            raise ValueError(f'bad lesson: {x["id"]}')
        if x.get('path'):
            if not (ROOT / x['path']).is_file() or not x['prediction'] or x['expected_speedup'] <= 1:
                raise ValueError(f'missing demo or prediction: {x["id"]}')
            if not isinstance(x.get('required_gpus', 1), int) or x.get('required_gpus', 1) < 1:
                raise ValueError(f'invalid GPU count: {x["id"]}')
        elif not x.get('children'):
            raise ValueError(f'no experiment: {x["id"]}')
        for key in x.get('prerequisites', []) + x.get('children', []):
            if key not in by_id:
                raise ValueError(f'unknown reference {key} in {x["id"]}')
    return lessons, by_id


def implementation_files(lesson):
    if not lesson.get('path'):
        return []
    source = (ROOT / lesson['path']).read_text()
    helpers = re.findall(r'^\s*#include\s+"([^"\n]+)"', source, re.M)
    return ['include/' + name for name in helpers if name not in ('benchmark.cuh', 'copy.cuh') and (ROOT / 'include' / name).is_file()]


def ordering(lessons, by_id):
    seen = set()
    visiting = set()
    result = []
    def visit(x):
        key = x['id']
        if key in seen:
            return
        if key in visiting:
            raise ValueError(f'prerequisite cycle at {key}')
        visiting.add(key)
        for prior in x.get('prerequisites', []):
            visit(by_id[prior])
        visiting.remove(key)
        seen.add(key)
        if x.get('path'):
            result.append(x)
    for group in GROUPS:
        for x in lessons:
            if x['group'] == group:
                visit(x)
    return result


def generate(lessons, by_id):
    order = ordering(lessons, by_id)
    state_path = ROOT / 'results' / 'experiments.json'
    measurements = json.loads(state_path.read_text())['latest'] if state_path.exists() else {}
    def status(x):
        r = measurements.get(x['id'], {})
        if r.get('correct'):
            return f"{r['speedup']:.2f}x" + (' ✓' if r['run_status'] == 'meets-prediction' else ' 待分析')
        if r.get('compiled'):
            if r.get('run_status') == 'requires-matching-topology':
                return '待多卡拓扑'
            return '待对应GPU' if r.get('run_status') == 'requires-matching-hardware' else '已编译'
        return '待验证'
    lines = ['# 学习顺序', '', '按策略先修关系展开。`✓` 表示性能结果已达到预测，学习状态单独维护。', '',
             '| 实验 | 算子 | 架构 | 预测 | 性能状态 | 先修 |', '|---|---|---|---:|---|---|']
    for x in order:
        priors = ', '.join(x.get('prerequisites', [])) or '-'
        helpers = ''.join(f' · [实现]({name})' for name in implementation_files(x))
        target = x['target']
        if x.get('required_gpus', 1) > 1:
            target += f" × {x['required_gpus']} GPU"
        lines.append(f"| [{x['id']}]({x['path']}){helpers} | {x['operator']} | {target} | {x['expected_speedup']:.2f}x | {status(x)} | {priors} |")
    (ROOT / 'LEARNING_ORDER.md').write_text('\n'.join(lines) + '\n')
    stamp_path = ROOT / 'codex-output' / 'learning' / 'progress.json'
    stamps = json.loads(stamp_path.read_text()) if stamp_path.exists() else {}
    progress = ['# 学习进度', '', f"已学习 {sum(x['learned'] for x in order)}/{len(order)} 个独立实验。", '',
                '勾选下表或修改 `curriculum.json` 中的 `learned`，再执行 `python3 tools/catalog.py progress`。', '']
    for group, title in GROUPS.items():
        group_lessons = [x for x in order if x['group'] == group]
        progress.extend([f'<details><summary>{title} {sum(x["learned"] for x in group_lessons)}/{len(group_lessons)}</summary>', ''])
        for x in group_lessons:
            progress.append(f"- [{'x' if x['learned'] else ' '}] [{x['id']}]({x['path']}) ({status(x)}) {stamps.get(x['id'], '')}".rstrip())
        progress.extend(['', '</details>', ''])
    (ROOT / 'LEARNING.md').write_text('\n'.join(progress))
    (ROOT / 'index.json').write_text(json.dumps({'lessons': order, 'strategy_groups': GROUPS}, ensure_ascii=False, indent=2)+'\n')
    print(f'{len(lessons)} entries, {len(order)} independently runnable experiments')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['index', 'check', 'find', 'progress', 'reset'])
    parser.add_argument('query', nargs='?')
    args = parser.parse_args()
    lessons, by_id = load()
    if args.command == 'find':
        if not args.query:
            parser.error('find requires a query')
        for x in lessons:
            if args.query.lower() in json.dumps(x, ensure_ascii=False).lower():
                print(x['id'], x['path'] or 'group', x['description'])
    elif args.command in ('progress', 'reset'):
        stamp_path = ROOT / 'codex-output' / 'learning' / 'progress.json'
        stamps = json.loads(stamp_path.read_text()) if stamp_path.exists() else {}
        checked = set(re.findall(r'^- \[x\] \[([^]\n]+)\]', (ROOT / 'LEARNING.md').read_text(), re.M)) if (ROOT / 'LEARNING.md').exists() else set()
        if args.command == 'reset' and args.query not in by_id:
            parser.error('reset requires a valid lesson ID')
        for x in lessons:
            if args.command == 'reset' and x['id'] == args.query:
                x['learned'] = False
                stamps.pop(x['id'], None)
            elif x['id'] in checked or x['learned']:
                x['learned'] = True
                stamps.setdefault(x['id'], datetime.now().strftime('%m-%d %H:%M'))
        curriculum = json.loads((ROOT / 'curriculum.json').read_text())
        curriculum['lessons'] = lessons
        (ROOT / 'curriculum.json').write_text(json.dumps(curriculum, ensure_ascii=False, indent=2)+'\n')
        stamp_path.parent.mkdir(parents=True, exist_ok=True)
        stamp_path.write_text(json.dumps(stamps, ensure_ascii=False, indent=2)+'\n')
        generate(lessons, by_id)
    elif args.command == 'index':
        generate(lessons, by_id)
    else:
        print(f'validated {len(ordering(lessons, by_id))} experiments and {len(lessons)} IDs')


if __name__ == '__main__':
    main()
