#!/usr/bin/env python3
"""Audit implemented strategies, actual measurement and architecture coverage."""
import argparse
from collections import Counter
import json
import re
import sys
from pathlib import Path

from catalog import ROOT, load, GROUPS
from deepgemm_survey import verify_registry as verify_deepgemm_registry
from hpc_ops_survey import verify_registry


def original_ids():
    survey = (ROOT/'STRATEGIES.md').read_text()
    strategy = survey.split('## 1. 数据搬运与布局', 1)[1].split('## Pack 策略细化', 1)[0]
    core = re.findall(r'^\| `([^`]+)` \|', strategy, re.M)
    pack = re.findall(r'^\| (packed-[\w-]+) \|', survey, re.M)
    return core, pack


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--require-profile',action='store_true')
    parser.add_argument('--all-architectures',action='store_true')
    parser.add_argument('--require-multi-gpu',action='store_true')
    args=parser.parse_args()
    lessons,by_id=load()
    core,pack=original_ids()
    assert len(core)==52 and len(pack)==22, 'survey inventory changed'
    extension = [x['id'] for x in lessons if x.get('source') == 'Tencent/hpc-ops']
    deepgemm = [x['id'] for x in lessons if x.get('source') == 'deepseek-ai/DeepGEMM']
    if extension:
        verify_registry()
    if deepgemm:
        verify_deepgemm_registry()
    if set(core+pack)-by_id.keys():
        raise SystemExit('missing strategy IDs: '+str(set(core+pack)-by_id.keys()))
    physical={x['path'] for x in lessons if x.get('path')}
    files={str(p.relative_to(ROOT)) for p in (ROOT/'kernels').rglob('*.cu')}
    if physical!=files:
        raise SystemExit('unregistered sources or missing entries: '+str(files^physical))
    evidence=json.loads((ROOT/'results/experiments.json').read_text())
    latest=evidence['latest']
    for key,attempts in evidence.get('attempts',{}).items():
        thresholds={x['expected_speedup'] for x in attempts}
        if len(thresholds)>1:
            raise SystemExit(f'prediction threshold changed for {key}: {thresholds}')
    results={}
    for x in lessons:
        if not x.get('path'):
            continue
        r=latest.get(x['id'],{})
        if not r.get('compiled') or not r.get('ptx') or not r.get('sass') or r.get('source_current') is False:
            state='待编译验证'
        elif r.get('correct') and r.get('source_current') is True and r['speedup']>=x['expected_speedup']:
            state='达到预测'
        elif r.get('run_status')=='requires-matching-hardware':
            state='等待架构'
        elif r.get('run_status')=='requires-matching-topology':
            state='等待多卡'
        elif r.get('correct'):
            state='待分析'
        else:
            state='待运行'
        results[x['id']]=state
    for x in lessons:
        if x.get('children'):
            children=[results[key] for key in x['children']]
            results[x['id']]='达到预测' if all(s=='达到预测' for s in children) else '待验证子项'
    runs=[x for x in lessons if x.get('path')]
    compatible=[x for x in runs if x['target'] in ('sm_90','sm_90a')]
    single_gpu=[x for x in compatible if x.get('required_gpus',1)==1]
    multi_gpu=[x for x in compatible if x.get('required_gpus',1)>1]
    profile_count=sum(bool(latest.get(x['id'],{}).get('source_metrics_available')) for x in single_gpu)
    multi_profile_count=sum(bool(latest.get(x['id'],{}).get('source_metrics_available') or latest.get(x['id'],{}).get('range_metrics_available')) for x in multi_gpu)
    summary=['# 课程覆盖审计','',f'原始策略 {len(core)} 个，Pack 子项 {len(pack)} 个，hpc-ops 扩展实验 {len(extension)} 个，DeepGEMM 扩展实验 {len(deepgemm)} 个。独立 CUDA 源文件 {len(physical)} 个，共 {len(runs)} 个实验配置。','',
             '| 范围 | 总数 | 达到预测 | 等待架构 | 等待多卡 | 其余待验证 |','|---|---:|---:|---:|---:|---:|']
    ranges=[('原始策略',core),('Pack 子项',pack),('hpc-ops 扩展',extension),('DeepGEMM 扩展',deepgemm),('所有独立实验',[x['id'] for x in runs]),
            ('Hopper 单卡实验',[x['id'] for x in single_gpu]),('Hopper 多卡实验',[x['id'] for x in multi_gpu])]
    for name,ids in ranges:
        c=Counter(results[k] for k in ids);summary.append(f'| {name} | {len(ids)} | {c["达到预测"]} | {c["等待架构"]} | {c["等待多卡"]} | {len(ids)-c["达到预测"]-c["等待架构"]-c["等待多卡"]} |')
    summary.extend(['',f'Hopper 单卡已具备双份源级 NCU 数据：{profile_count}/{len(single_gpu)}。',
                    f'Hopper 多卡已具备两组 NCU 数据（kernel 或 application-range）：{multi_profile_count}/{len(multi_gpu)}。','',
                    '## 硬件与验证未决项',''])
    for x in runs:
        if results[x['id']]!='达到预测':
            target=x['target'] if x.get('required_gpus',1)==1 else f'{x["target"]} × {x["required_gpus"]} GPU'
            summary.append(f'- [{x["id"]}](../{x["path"]}) — {target}，{results[x["id"]]}')
    summary.extend(['','## 初始策略逐项覆盖','','| 策略 ID | 状态 |','|---|---|'])
    for key in core+pack+extension+deepgemm:
        x=by_id[key];link=f'../{x["path"]}' if x.get('path') else '../LEARNING_ORDER.md'
        summary.append(f'| [{key}]({link}) | {results[key]} |')
    (ROOT/'results/COVERAGE.md').write_text('\n'.join(summary)+'\n')
    print(f'{len(physical)} CUDA source files, {len(runs)} experiment configurations')
    print(f'Hopper single GPU predicted gains: {sum(results[x["id"]]=="达到预测" for x in single_gpu)}/{len(single_gpu)}; source profiles: {profile_count}/{len(single_gpu)}')
    print(f'Hopper multi-GPU predicted gains: {sum(results[x["id"]]=="达到预测" for x in multi_gpu)}/{len(multi_gpu)}; waiting for topology: {sum(results[x["id"]]=="等待多卡" for x in multi_gpu)}')
    print(f'Other architectures: {sum(results[x["id"]]=="达到预测" for x in runs if x not in compatible)}/{len(runs)-len(compatible)} verified')
    if args.all_architectures:
        required=runs
    elif args.require_multi_gpu:
        required=compatible
    else:
        required=single_gpu + [x for x in multi_gpu if results[x['id']] != '等待多卡']
    if any(results[x['id']]!='达到预测' for x in required):
        sys.exit(1)
    if args.require_profile:
        for x in required:
            r=latest[x['id']]
            if not (r.get('source_metrics_available') or r.get('range_metrics_available')) or not r.get('ptx_diff_available'):
                sys.exit(1)
            for variant in ('baseline','optimized'):
                e=r['evidence'][variant]
                if not e['static_opcodes'] or not e['metrics'] or (not r.get('range_metrics_available') and not e['source_hotspots']):
                    sys.exit(1)


if __name__=='__main__':
    main()
