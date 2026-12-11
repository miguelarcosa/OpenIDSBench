#!/usr/bin/env python3
"""
OpenIDSBench - Step 16: Build a clean GitHub release tree.

Creates:
    /home/miguel/Documentos/OpenIDSBench-GitHub

from:
    /home/miguel/Documentos/OpenIDSBench

The frozen experimental project is never modified.
"""
from __future__ import annotations
import csv, hashlib, os, shutil, sys
from pathlib import Path

SOURCE = Path('/home/miguel/Documentos/OpenIDSBench')
DEST = Path('/home/miguel/Documentos/OpenIDSBench-GitHub')
DATASETS = ['UNSW-NB15','CICIDS2017','CSE-CIC-IDS2018']

EXCLUDED_DIR_NAMES = {'raw','interim','preprocessed','predictions','models','__pycache__','.git','exports'}
EXCLUDED_EXTENSIONS = {'.npy','.npz','.joblib','.pkl','.pickle','.pt','.pth','.ckpt','.onnx','.parquet','.feather'}
ALLOWED_EXTENSIONS = {'.py','.ps1','.sh','.csv','.txt','.json','.md','.tex','.yaml','.yml','.sha256','.pdf','.png','.svg','.bib','.cff'}
MAX_FILE_BYTES = 25 * 1024 * 1024

ROOT_FILES_IF_PRESENT = ['README.md','LICENSE','LICENSE.md','CITATION.cff','environment.yml','environment.yaml','requirements.txt','pyproject.toml','setup.cfg','setup.py']
ROOT_DIRS = ['scripts','results/cross_dataset','results/final_freeze','results/manuscript','paper/figure_data','paper/figures/pdf','paper/figures/png','paper/latex/tables','paper/latex/figures','paper/manuscript']
DATASET_SUBDIRS = ['scripts','audit','splits','results']

def sha256_file(path: Path, chunk_size=1024*1024):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(chunk_size), b''):
            h.update(chunk)
    return h.hexdigest()

def logical_rel(path: Path) -> Path:
    return path.absolute().relative_to(SOURCE.absolute())

def should_skip(path: Path):
    if set(path.parts) & EXCLUDED_DIR_NAMES:
        return True, 'excluded_directory'
    if path.suffix.lower() in EXCLUDED_EXTENSIONS:
        return True, 'excluded_extension'
    if path.suffix and path.suffix.lower() not in ALLOWED_EXTENSIONS:
        return True, 'unsupported_extension'
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return True, 'missing'
    if size > MAX_FILE_BYTES:
        return True, f'too_large_{size}'
    return False, ''

def copy_file(src: Path, copied, skipped):
    skip, reason = should_skip(src)
    rel = logical_rel(src)
    if skip:
        skipped.append({'path': rel.as_posix(), 'reason': reason, 'size_bytes': src.stat().st_size if src.exists() else ''})
        return
    dst = DEST / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    copied.append({'path': rel.as_posix(), 'size_bytes': dst.stat().st_size, 'sha256': sha256_file(dst)})

def walk_tree(base: Path, copied, skipped):
    if not base.exists():
        return
    for root, dirs, files in os.walk(base, followlinks=True):
        dirs[:] = [d for d in dirs if d not in EXCLUDED_DIR_NAMES]
        for name in files:
            src = Path(root) / name
            try:
                copy_file(src, copied, skipped)
            except ValueError:
                skipped.append({'path': str(src), 'reason': 'outside_logical_project', 'size_bytes': src.stat().st_size if src.exists() else ''})

def write_gitignore():
    content = '''# OpenIDSBench GitHub exclusions\n**/raw/\n**/interim/\n**/preprocessed/\n**/predictions/\n**/models/\n*.npy\n*.npz\n*.joblib\n*.pkl\n*.pickle\n*.pt\n*.pth\n*.ckpt\n*.onnx\n*.parquet\n*.feather\n**/__pycache__/\n*.pyc\n*.pyo\n.env\n.venv/\nvenv/\n.idea/\n.vscode/\n.DS_Store\nThumbs.db\nexports/\n'''
    (DEST/'.gitignore').write_text(content, encoding='utf-8')

def write_readme_stub():
    p = DEST/'README.md'
    if p.exists(): return
    p.write_text('''# OpenIDSBench\n\nOpenIDSBench is a reproducible, leakage-aware benchmark for machine-learning-based network intrusion detection under distribution shift and operational constraints.\n\nRaw datasets, large intermediate matrices, prediction arrays, and trained model binaries are not redistributed in this repository. Dataset provenance, audit metadata, protocol definitions, results, scripts, paper-ready tables/figures, and reproducibility manifests are retained.\n\nA complete manuscript-oriented README will replace this temporary file before public release.\n''', encoding='utf-8')

def write_reports(copied, skipped):
    meta = DEST/'release_metadata'; meta.mkdir(parents=True, exist_ok=True)
    with (meta/'github_release_manifest.csv').open('w', encoding='utf-8', newline='') as f:
        w=csv.DictWriter(f, fieldnames=['path','size_bytes','sha256']); w.writeheader(); w.writerows(sorted(copied,key=lambda x:x['path']))
    with (meta/'github_release_skipped.csv').open('w', encoding='utf-8', newline='') as f:
        w=csv.DictWriter(f, fieldnames=['path','reason','size_bytes']); w.writeheader(); w.writerows(sorted(skipped,key=lambda x:x['path']))
    summary = f'''OpenIDSBench GitHub release build\n{'='*72}\nSource: {SOURCE}\nDestination: {DEST}\nCopied files: {len(copied)}\nSkipped files: {len(skipped)}\nCopied bytes: {sum(int(x['size_bytes']) for x in copied)}\n\nThe frozen experimental source project was not modified.\n'''
    (meta/'github_release_summary.txt').write_text(summary, encoding='utf-8')

def audit_dest():
    large=[]; symlinks=[]; total=0
    for p in DEST.rglob('*'):
        if p.is_symlink(): symlinks.append(p.relative_to(DEST).as_posix())
        elif p.is_file():
            total += p.stat().st_size
            if p.stat().st_size > 50*1024*1024:
                large.append((p.stat().st_size,p.relative_to(DEST).as_posix()))
    print('\n=== FINAL AUDIT ===')
    print(f'Destination size: {total/(1024**2):.2f} MiB')
    print(f'Symlinks: {len(symlinks)}')
    print(f'Files >50 MiB: {len(large)}')
    if symlinks or large:
        for x in symlinks: print('SYMLINK ',x)
        for s,x in sorted(large, reverse=True): print('LARGE ',s,x)
        raise RuntimeError('Final audit failed')
    print('GITHUB_RELEASE_TREE_OK=True')

def main():
    try:
        if not SOURCE.is_dir(): raise RuntimeError(f'Source project not found: {SOURCE}')
        if DEST.exists(): raise RuntimeError(f'Destination already exists: {DEST}\nRename or remove it manually before rerunning.')
        DEST.mkdir(parents=True)
        copied=[]; skipped=[]
        print('OpenIDSBench - Step 16 GitHub publication tree')
        print('Source      :',SOURCE)
        print('Destination :',DEST)
        for name in ROOT_FILES_IF_PRESENT:
            p=SOURCE/name
            if p.is_file(): copy_file(p,copied,skipped)
        for rel_dir in ROOT_DIRS: walk_tree(SOURCE/rel_dir,copied,skipped)
        for dataset in DATASETS:
            ds=SOURCE/'datasets'/dataset
            print('Processing dataset:',dataset)
            if ds.is_symlink(): print('  symlink source:',os.readlink(ds))
            for sub in DATASET_SUBDIRS: walk_tree(ds/sub,copied,skipped)
        write_gitignore(); write_readme_stub()
        for generated in [DEST/'.gitignore',DEST/'README.md']:
            copied.append({'path':generated.relative_to(DEST).as_posix(),'size_bytes':generated.stat().st_size,'sha256':sha256_file(generated)})
        write_reports(copied,skipped); audit_dest()
        print('\nREADY_FOR_GIT_INIT=',DEST,sep='')
        return 0
    except Exception as exc:
        print('\nGITHUB_RELEASE_TREE_OK=False')
        print('ERROR:',exc,file=sys.stderr)
        return 1

if __name__=='__main__':
    raise SystemExit(main())
