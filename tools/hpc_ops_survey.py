#!/usr/bin/env python3
"""Check the pinned first-party hpc-ops kernel inventory and strategy links."""
import argparse
import json
import re
import subprocess
from pathlib import Path

from catalog import ROOT, load

SURVEY = ROOT / 'surveys' / 'hpc-ops'
EXTENSIONS = {'.cu', '.cuh', '.cpp', '.h', '.hpp', '.cc', '.c', '.ptx', '.py'}
NOISE = re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
ATTRIBUTES = {'__launch_bounds__', '__attribute__', '__align__', 'alignas', '__cluster_dims__'}


def mask(match):
    return ''.join('\n' if c == '\n' else ' ' for c in match.group())


def balanced(text, start, opening, closing):
    depth = 0
    for i in range(start, len(text)):
        depth += (text[i] == opening) - (text[i] == closing)
        if depth == 0:
            return i
    raise ValueError(f'unbalanced {opening} at offset {start}')


def cuda_entries(path, raw, markers=r'\b__global__\b'):
    code = NOISE.sub(mask, raw)
    definitions, declarations = [], []
    for marker in re.finditer(markers, code):
        cursor = marker.end()
        line = code.count('\n', 0, marker.start()) + 1
        while True:
            token = re.match(r'\s*(\w+)\s*\(', code[cursor:])
            if token:
                name = token[1]
                cursor = balanced(code, cursor + token.end() - 1, '(', ')') + 1
                if name not in ATTRIBUTES:
                    break
            else:
                token = re.match(r'\s*(?:[\w:]+\s+|\*\s*|&\s*)', code[cursor:])
                if not token:
                    raise ValueError(f'unresolved CUDA entry at {path}:{line}')
                cursor += token.end()
        tail = re.match(r'\s*([{;])', code[cursor:])
        if tail is None:
            raise ValueError(f'unresolved CUDA body at {path}:{line}')
        row = {'path': path, 'line': line, 'name': name}
        if tail[1] == ';':
            declarations.append(row)
        else:
            end = balanced(code, cursor + tail.end() - 1, '{', '}')
            row['end_line'] = code.count('\n', 0, end) + 1
            definitions.append(row)
    return definitions, declarations


def git(source, *args):
    return subprocess.check_output(['git', '-C', str(source), *args], text=True)


def inventory(source, revision):
    commit = git(source, 'rev-parse', revision).strip()
    files = git(source, 'ls-tree', '-r', '--name-only', commit).splitlines()
    first_party = [p for p in files if not p.startswith('3rd/') and Path(p).suffix in EXTENSIONS]
    kernels, declarations = [], []
    for path in first_party:
        raw = git(source, 'show', f'{commit}:{path}')
        if Path(path).suffix == '.py':
            if re.search(r'@(?:triton\.)?jit\b|@(?:tilelang\.)?jit\b|@T\.prim_func\b', raw):
                raise ValueError(f'new non-CUDA kernel family needs explicit review: {path}')
            continue
        if Path(path).suffix == '.ptx':
            if re.search(r'\.entry\s+\w+', raw):
                raise ValueError(f'new PTX entry needs explicit review: {path}')
            continue
        definitions, declared = cuda_entries(path, raw)
        kernels.extend(definitions)
        declarations.extend(declared)
    return dict(commit=commit, source_files_scanned=len(first_party),
                definition_files=len({x['path'] for x in kernels}),
                vendored_cutlass_headers=sum(p.startswith('3rd/cutlass/include/') for p in files),
                kernels=kernels, declarations=declarations)


def verify_registry():
    kernel_data = json.loads((SURVEY / 'kernel_inventory.json').read_text())
    pr_data = json.loads((SURVEY / 'pull_requests.json').read_text())
    meta, kernels = kernel_data['metadata'], kernel_data['kernels']
    prs = pr_data['pull_requests']
    lessons, by_id = load()
    new_ids = {x['id'] for x in lessons if x.get('source') == meta['repository']}
    assert new_ids == set(meta['new_strategy_ids']), 'survey extension differs from curriculum'
    assert meta['commit'] == pr_data['main_commit'], 'source and PR snapshots differ'
    assert len(kernels) == meta['kernel_definitions'] == meta['global_markers']
    assert not meta['unresolved_global_markers']
    assert len({(x['path'], x['line'], x['name']) for x in kernels}) == len(kernels)
    assert len({x['path'] for x in kernels}) == meta['definition_files']
    assert len(prs) == meta['pr_count'] == len({x['number'] for x in prs})
    assert max(x['number'] for x in prs) == meta['highest_pr']
    referenced = set()
    for row in kernels + prs:
        assert row['description'].strip()
        assert not set(row['strategy_ids']) - by_id.keys(), row
        referenced.update(row['strategy_ids'])
    assert new_ids <= referenced, 'missing source evidence for an extension'
    assert all(by_id[key]['target'] in ('sm_90', 'sm_90a') for key in new_ids)
    return meta, kernels, prs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, help='optional local Tencent/hpc-ops checkout')
    parser.add_argument('--revision', help='scan a new revision and output raw inventory')
    args = parser.parse_args()
    if args.revision:
        if args.source is None:
            parser.error('--revision requires --source')
        print(json.dumps(inventory(args.source, args.revision), ensure_ascii=False, indent=2))
        return
    meta, kernels, prs = verify_registry()
    if args.source is not None:
        actual = inventory(args.source, meta['commit'])
        dimensions = ('source_files_scanned', 'definition_files', 'vendored_cutlass_headers')
        assert all(actual[key] == meta[key] for key in dimensions), 'source inventory changed'
        assert not actual['declarations'], 'unreviewed declarations'
        fields = ('path', 'line', 'end_line', 'name')
        expected = [{key: row[key] for key in fields} for row in kernels]
        assert actual['kernels'] == expected, 'kernel inventory has unreviewed definitions'
    print(f'{len(kernels)} kernel definitions, {len(prs)} PRs, {len(meta["new_strategy_ids"])} H20 extensions')


if __name__ == '__main__':
    main()
