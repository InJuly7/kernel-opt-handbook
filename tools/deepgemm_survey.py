#!/usr/bin/env python3
"""Verify the DeepGEMM source snapshot and curriculum strategy registry."""
import argparse
import ast
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

from catalog import ROOT, load
from hpc_ops_survey import EXTENSIONS, cuda_entries, git

SURVEY = ROOT / 'surveys' / 'deepgemm'
FULL_DIFF_FLAGS = ['--no-ext-diff', '--no-textconv', '--no-color', '--no-renames',
                   '--full-index', '--no-indent-heuristic', '--diff-algorithm=myers', '--unified=0']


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
    source_data = json.loads((SURVEY / 'source_review.json').read_text())
    metadata, kernels = data['metadata'], data['kernels']
    prs = pull_data['pull_requests']
    sources = source_data['files']
    lessons, by_id = load()
    added = {x['id'] for x in lessons if x.get('source') == metadata['repository']}
    assert added == set(metadata['new_strategy_ids'])
    assert metadata['commit'] == pull_data['main_commit'] == source_data['commit']
    assert len(kernels) == metadata['kernel_definitions'] == len({(x['path'], x['line'], x['name']) for x in kernels})
    assert len({x['path'] for x in kernels}) == metadata['definition_files']
    assert dict(Counter(x['kind'] for x in kernels)) == metadata['kernel_kinds']
    assert len(prs) == metadata['pr_count'] == len({x['number'] for x in prs})
    assert max(x['number'] for x in prs) == metadata['highest_pr']
    assert dict(Counter(x['state'] for x in prs)) == metadata['pr_states']
    assert len(prs) == metadata['full_diff_count']
    assert pull_data['full_diff_flags'] == FULL_DIFF_FLAGS
    assert all(x['head'] and x['base'] and x['end'] and x['diff_sha256'] and x['source_diff_sha256']
               and 'full_diff_paths' in x for x in prs)
    assert len(sources) == metadata['source_review_count'] == metadata['source_files_scanned']
    assert len({x['path'] for x in sources}) == len(sources)
    assert {x['path'] for x in kernels} <= {x['path'] for x in sources}
    assert len({x['path'] for x in sources if x['kind'] == 'kernel 定义'}) == metadata['definition_files']
    assert set(metadata['second_pass_added_ids']) <= added
    references = set()
    for row in kernels + prs + sources:
        assert row['description'].strip()
        assert set(row['strategy_ids']) <= by_id.keys(), row
        references.update(row['strategy_ids'])
    assert added <= references, 'missing source evidence for a DeepGEMM strategy'
    return metadata, kernels, prs


def verify_source_files(source, revision):
    rows = json.loads((SURVEY / 'source_review.json').read_text())['files']
    tree = git(source, 'ls-tree', '-r', '-z', revision)
    blobs = {}
    for line in tree.split('\0'):
        if line:
            info, path = line.split('\t', 1)
            _, kind, blob = info.split()
            if kind == 'blob' and Path(path).suffix in EXTENSIONS:
                blobs[path] = blob
    assert blobs == {row['path']: row['blob'] for row in rows}, 'source file snapshot differs'
    for row in rows:
        content = git(source, 'show', f'{revision}:{row["path"]}').splitlines()
        assert len(content) == row['line_count'], row['path']
        for anchor in row['anchors']:
            offset = anchor['line'] - 1
            # CUDA entry marker may precede the function name on another line.
            context = content[offset:offset + (5 if row['kind'] == 'kernel 定义' else 1)]
            assert any(anchor['symbol'] in line for line in context), (row['path'], anchor)


def verify_full_diffs(source, prs):
    for row in prs:
        command = ['git', '-C', str(source), 'diff']
        revision = [row['base'], row['end']]
        diff = subprocess.check_output(command + FULL_DIFF_FLAGS + revision)
        assert hashlib.sha256(diff).hexdigest() == row['diff_sha256'], f'PR #{row["number"]} full diff differs'
        paths = subprocess.check_output(command + ['--no-renames', '--name-only', '-z'] + revision)
        assert [p.decode('utf-8') for p in paths.split(b'\0') if p] == row['full_diff_paths'], row['number']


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
        verify_source_files(args.source, metadata['commit'])
        refs = git(args.source, 'for-each-ref', '--format=%(refname) %(objectname)', 'refs/deepgemm-survey/pr/').splitlines()
        if refs:
            heads = {int(ref.rsplit('/', 1)[1]): sha for ref, sha in (line.split() for line in refs)}
            assert heads == {x['number']: x['head'] for x in prs}, 'PR source snapshot differs'
            verify_full_diffs(args.source, prs)
    print(f"DeepGEMM: {metadata['source_review_count']} source files, {metadata['kernel_definitions']} kernels, "
          f"{len(prs)} full PR diffs, {len(metadata['new_strategy_ids'])} experiments")


if __name__ == '__main__':
    main()
