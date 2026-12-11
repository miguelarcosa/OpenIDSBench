#!/usr/bin/env python3
"""
OpenIDSBench - Export manuscript evidence package (symlink-safe v2)

This version preserves logical project paths for datasets that are symlinked
to external storage (e.g., CSE-CIC-IDS2018 -> /media/...).

Default output:
    <OpenIDSBench>/exports/OpenIDSBench_manuscript_evidence.zip
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import sys
import zipfile
from pathlib import Path


DATASETS = [
    "UNSW-NB15",
    "CICIDS2017",
    "CSE-CIC-IDS2018",
]

EXPECTED_DIRS = [
    "paper/latex/tables",
    "paper/latex/figures",
    "paper/figures/pdf",
    "paper/figures/png",
    "paper/figure_data",
    "results/cross_dataset",
]

EXPECTED_CROSS_DATASET_FILES = [
    "results/cross_dataset/cross_dataset_summary.txt",
    "results/cross_dataset/friedman_test.csv",
    "results/cross_dataset/nemenyi_posthoc.csv",
    "results/cross_dataset/kendall_cross_dataset.csv",
    "results/cross_dataset/protocol_shift_mcc_drop.csv",
    "results/cross_dataset/pareto_by_block.csv",
    "results/cross_dataset/pareto_frequency.csv",
    "results/cross_dataset/input_provenance.csv",
    "results/cross_dataset/paper_artifacts_manifest.csv",
]

EXPECTED_STEP12_PAPER_FILES = [
    "paper/latex/tables/table_openidsbench_cross_dataset_ranks.tex",
    "paper/latex/tables/table_openidsbench_friedman_nemenyi.tex",
    "paper/latex/tables/table_openidsbench_protocol_sensitivity.tex",
    "paper/latex/tables/table_openidsbench_pareto_frequency.tex",

    "paper/latex/figures/fig_openidsbench_average_rank.tex",
    "paper/latex/figures/fig_openidsbench_protocol_shift.tex",
    "paper/latex/figures/fig_openidsbench_pareto_frequency.tex",
    "paper/latex/figures/fig_openidsbench_mcc_matrix.tex",

    "paper/figure_data/fig_openidsbench_average_rank.csv",
    "paper/figure_data/fig_openidsbench_protocol_shift.csv",
    "paper/figure_data/fig_openidsbench_pareto_frequency.csv",
    "paper/figure_data/fig_openidsbench_mcc_matrix.csv",

    "paper/figures/pdf/fig_openidsbench_average_rank.pdf",
    "paper/figures/pdf/fig_openidsbench_protocol_shift.pdf",
    "paper/figures/pdf/fig_openidsbench_pareto_frequency.pdf",
    "paper/figures/pdf/fig_openidsbench_mcc_matrix.pdf",

    "paper/figures/png/fig_openidsbench_average_rank.png",
    "paper/figures/png/fig_openidsbench_protocol_shift.png",
    "paper/figures/png/fig_openidsbench_pareto_frequency.png",
    "paper/figures/png/fig_openidsbench_mcc_matrix.png",
]

LIGHT_EXTENSIONS = {
    ".csv", ".txt", ".json", ".tex", ".md", ".sha256", ".yaml", ".yml"
}

EXCLUDED_DIR_NAMES = {
    "predictions",
    "raw",
    "interim",
    "preprocessed",
    "__pycache__",
}

MAX_LIGHT_FILE_BYTES = 25 * 1024 * 1024

FINAL_FREEZE_FILES = [
    "results/final_freeze/dataset_closure_status.csv",
    "results/final_freeze/verified_paper_artifacts.csv",
    "results/final_freeze/source_manifest_index.csv",
    "results/final_freeze/environment_snapshot.json",
    "results/final_freeze/pip_freeze.txt",
    "results/final_freeze/openidsbench_freeze_manifest.json",
    "results/final_freeze/README_FREEZE.md",
    "results/final_freeze/final_freeze_summary.txt",
]

MANUSCRIPT_EVIDENCE_FILES = [
    "results/manuscript/key_findings.csv",
    "results/manuscript/manuscript_evidence_map.csv",
    "results/manuscript/tables_figures_plan.csv",
    "paper/manuscript/manuscript_outline.md",
    "paper/manuscript/key_findings.md",
]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def locate_root(explicit: str | None) -> Path:
    if explicit:
        root = Path(explicit).expanduser().absolute()
        if (root / "datasets").is_dir() and (root / "paper").is_dir():
            return root
        raise RuntimeError(f"Not an OpenIDSBench root: {root}")

    cwd = Path.cwd().absolute()
    if (cwd / "datasets").is_dir() and (cwd / "paper").is_dir():
        return cwd

    here = Path(__file__).absolute()
    for parent in here.parents:
        if (parent / "datasets").is_dir() and (parent / "paper").is_dir():
            return parent

    default = Path("/home/miguel/Documentos/OpenIDSBench")
    if (default / "datasets").is_dir() and (default / "paper").is_dir():
        return default.absolute()

    raise RuntimeError(
        "Could not locate OpenIDSBench. Run from the project root or pass --root."
    )


def rel(root: Path, path: Path) -> str:
    """
    IMPORTANT: do not call resolve() here.
    Some datasets are symlinks to external disks. We want the logical project
    path inside the ZIP, e.g.:
      datasets/CSE-CIC-IDS2018/...
    not:
      /media/.../OpenIDSBench-data/datasets/CSE-CIC-IDS2018/...
    """
    root_abs = root.absolute()
    path_abs = path.absolute()
    return path_abs.relative_to(root_abs).as_posix()


def verify_structure(root: Path) -> None:
    print("=" * 78)
    print("OpenIDSBench - Manuscript evidence export")
    print("=" * 78)
    print(f"Project root: {root}")
    print("[1/6] Verificando estructura")

    missing = []
    for item in EXPECTED_DIRS:
        p = root / item
        status = "OK" if p.is_dir() else "MISSING"
        print(f"  {status:7s} {item}")
        if not p.is_dir():
            missing.append(item)

    if missing:
        raise RuntimeError(
            "Required directories are missing:\n  - " + "\n  - ".join(missing)
        )


def verify_required_files(root: Path) -> None:
    print()
    print("[2/6] Verificando artefactos esenciales de Step 12")

    required = EXPECTED_CROSS_DATASET_FILES + EXPECTED_STEP12_PAPER_FILES
    missing = []

    for item in required:
        p = root / item
        status = "OK" if p.is_file() else "MISSING"
        print(f"  {status:7s} {item}")
        if not p.is_file():
            missing.append(item)

    if missing:
        raise RuntimeError(
            "Required Step-12 files are missing:\n  - "
            + "\n  - ".join(missing)
        )


def detect_manifest_columns(fieldnames: list[str]) -> tuple[str, str | None, str | None]:
    lower = {name.lower(): name for name in fieldnames}

    path_col = next(
        (lower[x] for x in ("path", "file", "filepath", "relative_path") if x in lower),
        None,
    )
    if path_col is None:
        raise RuntimeError(
            f"Could not identify path column in manifest. Columns: {fieldnames}"
        )

    hash_col = next(
        (lower[x] for x in ("sha256", "sha_256", "hash") if x in lower),
        None,
    )
    size_col = next(
        (lower[x] for x in ("size_bytes", "bytes", "size") if x in lower),
        None,
    )

    return path_col, hash_col, size_col


def verify_step12_manifest(root: Path) -> list[Path]:
    print()
    print("[3/6] Verificando paper_artifacts_manifest.csv")

    manifest = root / "results/cross_dataset/paper_artifacts_manifest.csv"

    with manifest.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise RuntimeError("Step-12 manifest has no header.")
        rows = list(reader)
        path_col, hash_col, size_col = detect_manifest_columns(reader.fieldnames)

    if not rows:
        raise RuntimeError("Step-12 manifest is empty.")

    verified_paths: list[Path] = []
    failures: list[str] = []

    for row in rows:
        raw_path = (row.get(path_col) or "").strip()
        if not raw_path:
            failures.append("Manifest row with empty path.")
            continue

        p = root / raw_path
        if not p.is_file():
            failures.append(f"MISSING: {raw_path}")
            continue

        if size_col:
            raw_size = (row.get(size_col) or "").strip()
            if raw_size:
                try:
                    expected_size = int(float(raw_size))
                    if p.stat().st_size != expected_size:
                        failures.append(
                            f"SIZE MISMATCH: {raw_path} "
                            f"(manifest={expected_size}, actual={p.stat().st_size})"
                        )
                        continue
                except ValueError:
                    pass

        if hash_col:
            expected_hash = (row.get(hash_col) or "").strip().lower()
            if expected_hash:
                actual_hash = sha256_file(p)
                if actual_hash.lower() != expected_hash:
                    failures.append(
                        f"HASH MISMATCH: {raw_path}\n"
                        f"    expected={expected_hash}\n"
                        f"    actual  ={actual_hash}"
                    )
                    continue

        verified_paths.append(p)

    print(f"  Entradas del manifiesto: {len(rows)}")
    print(f"  Archivos verificados   : {len(verified_paths)}")
    print(f"  Fallos                 : {len(failures)}")

    if failures:
        for failure in failures:
            print("  " + failure)
        raise RuntimeError(
            "Step-12 manifest verification failed. ZIP was not created."
        )

    print("  STEP12_MANIFEST_OK=True")
    return verified_paths


def should_skip_light_file(path: Path) -> bool:
    if any(part in EXCLUDED_DIR_NAMES for part in path.parts):
        return True
    if path.suffix.lower() not in LIGHT_EXTENSIONS:
        return True
    try:
        return path.stat().st_size > MAX_LIGHT_FILE_BYTES
    except FileNotFoundError:
        return True


def add_tree_light(base: Path, out: set[Path]) -> None:
    if not base.is_dir():
        return

    # Path.rglob() traverses a symlinked base directory while preserving
    # the logical path prefix. Do not resolve() returned paths.
    for p in base.rglob("*"):
        if p.is_file() and not should_skip_light_file(p):
            out.add(p.absolute())


def collect_files(root: Path, step12_paths: list[Path]) -> list[Path]:
    print()
    print("[4/6] Reuniendo evidencia")

    selected: set[Path] = {p.absolute() for p in step12_paths}

    add_tree_light(root / "results/cross_dataset", selected)

    for item in MANUSCRIPT_EVIDENCE_FILES + FINAL_FREEZE_FILES:
        p = root / item
        if p.is_file():
            selected.add(p.absolute())

    for dataset in DATASETS:
        ds = root / "datasets" / dataset

        if ds.is_symlink():
            print(f"  SYMLINK {dataset}: {os.readlink(ds)}")
        elif ds.exists():
            print(f"  LOCAL   {dataset}")

        for subdir in (
            "audit",
            "splits",
            "results/consolidated",
            "results/operational",
        ):
            add_tree_light(ds / subdir, selected)

        results_dir = ds / "results"
        if results_dir.is_dir():
            for model_dir in results_dir.iterdir():
                if not model_dir.is_dir():
                    continue
                if model_dir.name.lower() in {
                    "operational", "consolidated", "predictions", "raw"
                }:
                    continue

                for p in model_dir.rglob("*"):
                    if not p.is_file():
                        continue
                    if "predictions" in p.parts:
                        continue
                    if should_skip_light_file(p):
                        continue
                    selected.add(p.absolute())

    # Validate logical containment without resolving symlinks.
    valid_files = []
    for p in selected:
        try:
            rel(root, p)
        except ValueError as exc:
            raise RuntimeError(
                f"Logical path escaped project root: {p}"
            ) from exc
        valid_files.append(p)

    files = sorted(valid_files, key=lambda p: rel(root, p))
    total_bytes = sum(p.stat().st_size for p in files)

    print(f"  Archivos seleccionados : {len(files)}")
    print(f"  Tamaño sin comprimir   : {total_bytes / (1024**2):.2f} MiB")

    categories = {}
    for p in files:
        top = rel(root, p).split("/", 1)[0]
        categories[top] = categories.get(top, 0) + 1

    for category, count in sorted(categories.items()):
        print(f"  {category:12s}: {count} archivos")

    return files


def make_internal_manifest(root: Path, files: list[Path]) -> tuple[bytes, bytes]:
    rows = []
    for p in files:
        rows.append({
            "path": rel(root, p),
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })

    csv_buf = io.StringIO()
    writer = csv.DictWriter(
        csv_buf,
        fieldnames=["path", "size_bytes", "sha256"],
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)

    inventory = [
        "OpenIDSBench manuscript evidence package",
        "=" * 78,
        f"Project root at export time: {root}",
        f"Files: {len(files)}",
        "",
        "Included:",
        "- Step-12 cross-dataset results and paper artifacts",
        "- manuscript evidence-map files when available",
        "- final-freeze metadata when available",
        "- lightweight dataset audit/split/consolidated/operational/model summaries",
        "",
        "Excluded:",
        "- raw datasets",
        "- interim/preprocessed matrices",
        "- prediction arrays",
        "- trained model binaries",
        "- large NumPy/NPZ artifacts",
        "",
        "Files:",
    ]
    inventory.extend(rel(root, p) for p in files)

    return (
        csv_buf.getvalue().encode("utf-8"),
        ("\n".join(inventory) + "\n").encode("utf-8"),
    )


def create_zip(root: Path, files: list[Path], output: Path) -> None:
    print()
    print("[5/6] Creando ZIP")

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()

    manifest_bytes, inventory_bytes = make_internal_manifest(root, files)

    with zipfile.ZipFile(
        output,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
        allowZip64=True,
    ) as zf:
        for p in files:
            zf.write(p, arcname=rel(root, p))

        zf.writestr("_EXPORT_MANIFEST_SHA256.csv", manifest_bytes)
        zf.writestr("_EXPORT_INVENTORY.txt", inventory_bytes)

    print(f"  ZIP: {output}")
    print(f"  Tamaño: {output.stat().st_size / (1024**2):.2f} MiB")
    print(f"  SHA256: {sha256_file(output)}")


def verify_zip(root: Path, files: list[Path], output: Path) -> None:
    print()
    print("[6/6] Verificando ZIP")

    expected = {rel(root, p) for p in files}
    expected.update({
        "_EXPORT_MANIFEST_SHA256.csv",
        "_EXPORT_INVENTORY.txt",
    })

    with zipfile.ZipFile(output, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupted ZIP member: {bad}")
        actual = set(zf.namelist())

    missing = expected - actual
    unexpected = actual - expected

    print(f"  Esperados : {len(expected)}")
    print(f"  Presentes : {len(actual)}")
    print(f"  Faltantes : {len(missing)}")
    print(f"  Extra     : {len(unexpected)}")

    if missing:
        raise RuntimeError(
            "ZIP verification failed; missing members:\n  - "
            + "\n  - ".join(sorted(missing))
        )

    print()
    print("EXPORT_ZIP_OK=True")
    print(f"UPLOAD_THIS_FILE={output}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    try:
        root = locate_root(args.root)

        output = (
            Path(args.output).expanduser().absolute()
            if args.output
            else root / "exports" / "OpenIDSBench_manuscript_evidence.zip"
        )

        verify_structure(root)
        verify_required_files(root)
        step12_paths = verify_step12_manifest(root)
        files = collect_files(root, step12_paths)
        create_zip(root, files, output)
        verify_zip(root, files, output)
        return 0

    except Exception as exc:
        print()
        print("EXPORT_ZIP_OK=False")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
