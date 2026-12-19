#!/usr/bin/env python3
"""Verify the DeepGEMM source snapshot and curriculum strategy registry."""
import argparse
import ast
import json
from collections import Counter
from pathlib import Path

from catalog import ROOT, load
from hpc_ops_survey import EXTENSIONS, cuda_entries, git

SURVEY = ROOT / 'surveys' / 'deepgemm'


def inventory(source, revision):
    commit = git(source, 'rev-parse', revision).strip()
    paths = git(source, 'ls-tree', '-r', '--name-only', commit).splitlines()
    paths = [path for path in paths if Path(path).suffix in EXTENSIONS]
    cuda, triton, tilelang, declarations = [], [], [], []
    for path in paths:
        raw = git(source, 'show', f'{commit}:{path}')
        if path.endswith('.py'):
            for node in ast.walk(ast.parse(raw, filename=path)):
                if not isinstance(node, ast.FunctionDef):
                    continue
                for decorator in node.decorator_list:
                    name = ast.unparse(decorator.func if isinstance(decorator, ast.Call) else decorator)
                    if name in ('triton.jit', 'T.prim_func'):
                        kind = 'triton' if name == 'triton.jit' else 'tilelang'
                        entries = triton if kind == 'triton' else tilelang
                        entries.append(dict(path=path, line=decorator.lineno, end_line=node.end_lineno,
                                            name=node.name, kind=kind))
            continue
        definitions, declared = cuda_entries(path, raw, r'\b(?:__global__|CUTLASS_GLOBAL)\b')
        cuda.extend(dict(row, kind='cuda') for row in definitions)
        declarations.extend(declared)
    kernels = cuda + triton + tilelang
    return dict(commit=commit, source_files_scanned=len(paths), kernel_definitions=len(kernels),
                definition_files=len({x['path'] for x in kernels}), declarations=declarations,
                kernels=kernels)


def verify_registry():
    data = json.loads((SURVEY / 'kernel_inventory.json').read_text())
    pull_data = json.loads((SURVEY / 'pull_requests.json').read_text())
    metadata, kernels = data['metadata'], data['kernels']
    prs = pull_data['pull_requests']
    lessons, by_id = load()
    added = {x['id'] for x in lessons if x.get('source') == metadata['repository']}
    assert added == set(metadata['new_strategy_ids'])
    assert metadata['commit'] == pull_data['main_commit']
    assert len(kernels) == metadata['kernel_definitions'] == len({(x['path'], x['line'], x['name']) for x in kernels})
    assert len({x['path'] for x in kernels}) == metadata['definition_files']
    assert dict(Counter(x['kind'] for x in kernels)) == metadata['kernel_kinds']
    assert len(prs) == metadata['pr_count'] == len({x['number'] for x in prs})
    assert max(x['number'] for x in prs) == metadata['highest_pr']
    assert dict(Counter(x['state'] for x in prs)) == metadata['pr_states']
    assert all(x['head'] and x['base'] and x['end'] and x['diff_sha256'] for x in prs)
    references = set()
    for row in kernels + prs:
        assert row['description'].strip()
        assert set(row['strategy_ids']) <= by_id.keys(), row
        references.update(row['strategy_ids'])
    assert added <= references, 'missing source evidence for a DeepGEMM strategy'
    return metadata, kernels, prs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, help='optional checkout with the pinned commit')
    args = parser.parse_args()
    metadata, kernels, prs = verify_registry()
    if args.source:
        scan = inventory(args.source, metadata['commit'])
        fields = ('path', 'line', 'end_line', 'name', 'kind')
        key = lambda row: tuple(row[field] for field in fields)
        assert sorted(map(key, scan['kernels'])) == sorted(map(key, kernels)), 'kernel snapshot differs'
        assert not scan['declarations']
        assert scan['source_files_scanned'] == metadata['source_files_scanned']
        refs = git(args.source, 'for-each-ref', '--format=%(refname) %(objectname)', 'refs/deepgemm-survey/pr/').splitlines()
        if refs:
            heads = {int(ref.rsplit('/', 1)[1]): sha for ref, sha in (line.split() for line in refs)}
            assert heads == {x['number']: x['head'] for x in prs}, 'PR source snapshot differs'
    print(f"DeepGEMM: {metadata['kernel_definitions']} kernels, {len(prs)} PR diffs, {len(metadata['new_strategy_ids'])} new experiments")


if __name__ == '__main__':
    main()
