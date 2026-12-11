#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

FREEZE_VERSION = "OpenIDSBench-v1.0-experimental-freeze"
DATASETS = ["UNSW-NB15", "CICIDS2017", "CSE-CIC-IDS2018"]
MODELS = ["LR", "DT", "RF", "XGB", "MLP"]

META_SUFFIXES = {
    ".csv", ".json", ".txt", ".tex", ".md", ".yaml", ".yml",
    ".sha256", ".log", ".joblib", ".pkl", ".pickle", ".ubj", ".bin"
}
SPECIAL_NAMES = {"preprocessor.npz", "requirements.txt", "environment.yml",
                 "environment.yaml", "system_info.txt"}


def root() -> Path:
    here = Path(__file__).resolve()
    for p in [here.parent.parent, here.parent, Path.cwd().resolve()]:
        if (p / "datasets").exists() and (p / "scripts").exists():
            return p
    raise RuntimeError("Cannot locate OpenIDSBench root")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path, project: Path) -> str:
    return str(path.relative_to(project))


def cmd(args, cwd=None) -> str:
    try:
        r = subprocess.run(args, cwd=cwd, text=True, capture_output=True)
        if r.returncode == 0:
            return (r.stdout or "").strip()
        return f"ERROR({r.returncode}): {(r.stderr or r.stdout or '').strip()}"
    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}"


def version(name: str) -> str:
    try:
        m = __import__(name)
        return str(getattr(m, "__version__", "unknown"))
    except Exception as e:
        return f"unavailable:{type(e).__name__}"


def all_true(s: pd.Series) -> bool:
    if s.dtype == bool:
        return bool(s.fillna(False).all())
    x = s.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    )
    return bool(x.fillna(False).all())


def consistency_path(project: Path, dataset: str) -> Path:
    b = project / "datasets" / dataset / "results" / "operational"
    return (b / "predictive_consistency_definitive.csv"
            if dataset == "UNSW-NB15"
            else b / "predictive_consistency.csv")


def pareto_path(project: Path, dataset: str) -> Path:
    b = project / "datasets" / dataset / "results" / "operational"
    return (b / "pareto_input_definitive.csv"
            if dataset == "UNSW-NB15"
            else b / "pareto_input.csv")


def verify_datasets(project: Path) -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        cp = consistency_path(project, dataset)
        pp = pareto_path(project, dataset)
        if not cp.exists():
            raise FileNotFoundError(cp)
        if not pp.exists():
            raise FileNotFoundError(pp)

        c = pd.read_csv(cp)
        p = pd.read_csv(pp)

        flags = [x for x in c.columns
                 if x.startswith("mcc_consistent") or x == "predictive_consistent"]
        if not flags:
            raise RuntimeError(f"No consistency flag in {cp}")
        ok = all(all_true(c[x]) for x in flags)

        if len(c) != 15 or not ok:
            raise RuntimeError(
                f"{dataset}: invalid predictive consistency "
                f"(rows={len(c)}, all_true={ok})"
            )
        if len(p) != 15:
            raise RuntimeError(f"{dataset}: expected 15 Pareto rows, got {len(p)}")

        dpath = project / "datasets" / dataset
        rows.append({
            "dataset": dataset,
            "dataset_path": rel(dpath, project),
            "dataset_realpath": str(dpath.resolve()),
            "dataset_is_symlink": dpath.is_symlink(),
            "consistency_file": rel(cp, project),
            "consistency_rows": len(c),
            "consistency_all_true": ok,
            "pareto_file": rel(pp, project),
            "pareto_rows": len(p),
            "closed": True,
        })
    return pd.DataFrame(rows)


def verify_step12(project: Path):
    base = project / "results" / "cross_dataset"
    summary = base / "cross_dataset_summary.txt"
    manifest = base / "paper_artifacts_manifest.csv"
    normalized = base / "normalized_cross_dataset.csv"
    for p in [summary, manifest, normalized]:
        if not p.exists():
            raise FileNotFoundError(p)

    text = summary.read_text(encoding="utf-8", errors="replace")
    for marker in [
        "STEP12_CROSS_DATASET_OK=True",
        "STEP12_PAPER_ARTIFACTS_OK=True",
    ]:
        if marker not in text:
            raise RuntimeError(f"Missing Step 12 marker: {marker}")

    if len(pd.read_csv(normalized)) != 45:
        raise RuntimeError("Step 12 normalized table must have 45 rows")
    return manifest


def paper_manifests(project: Path) -> list[Path]:
    found = []
    explicit = [
        project / "results" / "cross_dataset" / "paper_artifacts_manifest.csv",
        project / "datasets" / "CSE-CIC-IDS2018" /
        "results" / "operational" / "paper_artifacts_manifest.csv",
    ]
    for p in explicit:
        if p.exists():
            found.append(p)

    for d in DATASETS:
        b = project / "datasets" / d / "results"
        if b.exists():
            found.extend(b.rglob("paper_artifacts_manifest.csv"))

    uniq = {str(p.resolve()): p for p in found}
    return sorted(uniq.values(), key=str)


def verify_paper_artifacts(project: Path, manifests: list[Path]) -> pd.DataFrame:
    rows = []
    for m in manifests:
        df = pd.read_csv(m)
        if "relative_path" not in df.columns:
            raise RuntimeError(f"No relative_path column in {m}")
        for _, r in df.iterrows():
            p = project / str(r["relative_path"])
            if not p.exists():
                raise FileNotFoundError(
                    f"Missing paper artifact {r['relative_path']} "
                    f"referenced by {rel(m, project)}"
                )
            rows.append({
                "source_manifest": rel(m, project),
                "artifact_type": str(r.get("artifact_type", "")),
                "relative_path": rel(p, project),
                "bytes": p.stat().st_size,
                "sha256": sha256(p),
            })
    return pd.DataFrame(rows)


def wanted(path: Path) -> bool:
    return (
        path.is_file()
        and (path.suffix.lower() in META_SUFFIXES or path.name in SPECIAL_NAMES)
    )


def build_inventory(project: Path) -> pd.DataFrame:
    items = {}

    def add(p: Path, category: str):
        if p.is_file():
            items.setdefault(rel(p, project), (p, category))

    for p in (project / "scripts").rglob("*.py"):
        add(p, "script")

    paper = project / "paper"
    if paper.exists():
        for p in paper.rglob("*"):
            if p.is_file():
                add(p, "paper")

    global_results = project / "results"
    if global_results.exists():
        for p in global_results.rglob("*"):
            if wanted(p):
                add(p, "global_result")

    for d in DATASETS:
        dr = project / "datasets" / d
        for sub, cat in [
            ("results", "dataset_result"),
            ("artifacts", "frozen_artifact"),
            ("audit", "dataset_audit"),
            ("splits", "split_metadata"),
            ("interim", "interim_metadata"),
            ("preprocessed", "preprocessing_metadata"),
        ]:
            b = dr / sub
            if b.exists():
                for p in b.rglob("*"):
                    if wanted(p):
                        add(p, cat)

    rows = []
    for rp in sorted(items):
        p, cat = items[rp]
        rows.append({
            "category": cat,
            "relative_path": rp,
            "bytes": p.stat().st_size,
            "sha256": sha256(p),
        })

    if not rows:
        raise RuntimeError("Empty freeze inventory")
    return pd.DataFrame(rows)


def environment(project: Path) -> dict:
    git_head = cmd(["git", "rev-parse", "HEAD"], cwd=project)
    git_status = cmd(["git", "status", "--porcelain=v1"], cwd=project)

    return {
        "freeze_version": FREEZE_VERSION,
        "freeze_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy_version": version("numpy"),
        "pandas_version": version("pandas"),
        "scipy_version": version("scipy"),
        "scikit_learn_version": version("sklearn"),
        "xgboost_version": version("xgboost"),
        "joblib_version": version("joblib"),
        "psutil_version": version("psutil"),
        "matplotlib_version": version("matplotlib"),
        "git_head": git_head,
        "git_dirty": bool(git_status and not git_status.startswith("ERROR")),
        "git_status_porcelain": git_status,
        "datasets": DATASETS,
        "models": MODELS,
        "scope": {
            "datasets": 3,
            "models": 5,
            "protocol_stages_per_dataset": 3,
            "observations": 45,
            "complete_rank_blocks": 9,
        },
        "policy": (
            "Step 13 hashes scripts, result metadata/tables, paper artifacts, "
            "frozen model artifacts and critical preprocessing metadata. "
            "Raw datasets and large NPY/NPZ prediction/feature matrices are "
            "not re-hashed; their provenance remains in prior audit/manifests."
        ),
    }


def main():
    project = root()
    out = project / "results" / "final_freeze"
    out.mkdir(parents=True, exist_ok=True)

    print("OpenIDSBench - Step 13 Final Benchmark Freeze")
    print("=" * 72)

    status = verify_datasets(project)
    step12_manifest = verify_step12(project)
    manifests = paper_manifests(project)
    verified = verify_paper_artifacts(project, manifests)
    inventory = build_inventory(project)
    env = environment(project)

    status.to_csv(out / "dataset_closure_status.csv", index=False)
    verified.to_csv(out / "verified_paper_artifacts.csv", index=False)
    inventory.to_csv(out / "freeze_file_inventory.csv", index=False)

    pd.DataFrame([
        {
            "relative_path": rel(p, project),
            "bytes": p.stat().st_size,
            "sha256": sha256(p),
        }
        for p in manifests
    ]).to_csv(out / "source_manifest_index.csv", index=False)

    (out / "environment_snapshot.json").write_text(
        json.dumps(env, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out / "pip_freeze.txt").write_text(
        cmd([sys.executable, "-m", "pip", "freeze"]) + "\n",
        encoding="utf-8",
    )

    readme = [
        "# OpenIDSBench experimental freeze",
        "",
        f"Freeze version: `{FREEZE_VERSION}`",
        "",
        "The experimental phase is frozen. Step 13 performs no model training.",
        "",
        f"- Datasets closed: {len(status)}/{len(DATASETS)}",
        "- Predictive consistency: all true",
        "- Step 12 cross-dataset closure: verified",
        f"- Paper manifests discovered: {len(manifests)}",
        f"- Referenced paper artifacts verified: {len(verified)}",
        f"- Files hashed in freeze inventory: {len(inventory)}",
        f"- Bytes hashed: {int(inventory['bytes'].sum())}",
        "",
        "## Freeze policy",
        "",
        "- Included: scripts, result metadata/tables, paper artifacts, frozen "
        "models, audit/split/interim metadata and critical preprocessing manifests.",
        "- Excluded from re-hashing: raw datasets and large NPY/NPZ feature or "
        "prediction matrices, except `preprocessor.npz`.",
        "- Their provenance remains represented by previous dataset-specific "
        "audit and manifest artifacts.",
        "",
        "STEP13_FINAL_FREEZE_OK=True",
        "OPENIDSBENCH_EXPERIMENTAL_PHASE_CLOSED=True",
        "",
    ]
    (out / "README_FREEZE.md").write_text(
        "\n".join(readme), encoding="utf-8"
    )

    # Hash all inventory source files plus Step 13 metadata generated so far.
    sha_lines = [
        f"{r.sha256}  {r.relative_path}"
        for r in inventory.itertuples(index=False)
    ]
    generated = [
        out / "dataset_closure_status.csv",
        out / "verified_paper_artifacts.csv",
        out / "freeze_file_inventory.csv",
        out / "source_manifest_index.csv",
        out / "environment_snapshot.json",
        out / "pip_freeze.txt",
        out / "README_FREEZE.md",
    ]
    generated_rows = []
    for p in generated:
        generated_rows.append({
            "relative_path": rel(p, project),
            "bytes": p.stat().st_size,
            "sha256": sha256(p),
        })
        sha_lines.append(f"{sha256(p)}  {rel(p, project)}")

    gen_df = pd.DataFrame(generated_rows)
    gen_path = out / "generated_freeze_files.csv"
    gen_df.to_csv(gen_path, index=False)
    sha_lines.append(f"{sha256(gen_path)}  {rel(gen_path, project)}")

    sha_path = out / "SHA256SUMS.txt"
    sha_path.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    manifest = {
        "freeze_version": FREEZE_VERSION,
        "freeze_utc": env["freeze_utc"],
        "datasets": DATASETS,
        "models": MODELS,
        "dataset_closure_all_true": bool(
            status["closed"].all() and status["consistency_all_true"].all()
        ),
        "step12_manifest": rel(step12_manifest, project),
        "paper_manifests": [rel(p, project) for p in manifests],
        "verified_paper_artifacts_count": int(len(verified)),
        "freeze_inventory_file_count": int(len(inventory)),
        "freeze_inventory_total_bytes": int(inventory["bytes"].sum()),
        "canonical_hash_list": rel(sha_path, project),
        "environment_snapshot": rel(out / "environment_snapshot.json", project),
        "git_head": env["git_head"],
        "git_dirty": env["git_dirty"],
        "closure_markers": {
            "STEP13_FINAL_FREEZE_OK": True,
            "OPENIDSBENCH_EXPERIMENTAL_PHASE_CLOSED": True,
        },
    }
    (out / "openidsbench_freeze_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    summary = [
        "OpenIDSBench - Step 13 Final Benchmark Freeze",
        "=" * 72,
        "",
        f"Freeze version: {FREEZE_VERSION}",
        f"Datasets closed: {len(status)}/{len(DATASETS)}",
        "Predictive consistency: all true",
        "Step 12 closure: verified",
        f"Paper manifests discovered: {len(manifests)}",
        f"Paper artifacts verified: {len(verified)}",
        f"Frozen files hashed: {len(inventory)}",
        f"Frozen bytes hashed: {int(inventory['bytes'].sum())}",
        f"Git HEAD: {env['git_head']}",
        f"Git dirty: {env['git_dirty']}",
        "",
        "STEP13_FINAL_FREEZE_OK=True",
        "OPENIDSBENCH_EXPERIMENTAL_PHASE_CLOSED=True",
        "",
    ]
    (out / "final_freeze_summary.txt").write_text(
        "\n".join(summary), encoding="utf-8"
    )

    print()
    print(status[
        ["dataset", "consistency_rows", "consistency_all_true",
         "pareto_rows", "closed"]
    ].to_string(index=False))
    print()
    print(f"Paper manifests discovered: {len(manifests)}")
    print(f"Paper artifacts verified: {len(verified)}")
    print(f"Frozen files hashed: {len(inventory)}")
    print(f"Frozen bytes hashed: {int(inventory['bytes'].sum())}")
    print(f"Results: {out}")
    print()
    print("STEP13_FINAL_FREEZE_OK=True")
    print("OPENIDSBENCH_EXPERIMENTAL_PHASE_CLOSED=True")


if __name__ == "__main__":
    main()
