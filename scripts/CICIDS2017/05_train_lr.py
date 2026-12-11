#!/usr/bin/env python3
"""OpenIDSBench - CICIDS2017 - Step 05 v2: Logistic Regression.

Selection policy
----------------
P1_random:
  HPO on the frozen validation split; final refit on train+validation.

P2_cross_day / P3_clean_cross_day:
  HPO on an internal stratified 85/15 split of the frozen Monday-Wednesday
  training block (seed=0). Thursday is NOT used for HPO; it is evaluated as an
  OOD diagnostic holdout. Final refit uses all Monday-Wednesday rows. Friday
  remains the untouched final test set.

Primary HPO metric: MCC. Threshold fixed at 0.5.
"""
from __future__ import annotations

import json, logging, platform, sys, time, warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
    balanced_accuracy_score, confusion_matrix, f1_score, matthews_corrcoef,
    precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedShuffleSplit

DATASET = "CICIDS2017"
PROTOCOLS = ["P1_random", "P2_cross_day", "P3_clean_cross_day"]
C_VALUES = [0.01, 0.1, 1.0, 10.0, 100.0]
CLASS_WEIGHTS = [None, "balanced"]
SEED = 0
MAX_ITER = 1000
TOL = 1e-4


def root_dir():
    p = Path(__file__).resolve().parents[2]
    return p if (p / "datasets").exists() else Path.cwd().resolve()


def get_logger(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger("cicids2017.lr.v2")
    lg.setLevel(logging.INFO); lg.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(path, mode="w", encoding="utf-8")
    sh = logging.StreamHandler(sys.stdout)
    fh.setFormatter(fmt); sh.setFormatter(fmt)
    lg.addHandler(fh); lg.addHandler(sh)
    return lg


def metrics(y_true, y_pred, y_score):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
        "fpr": fp / (fp + tn) if (fp + tn) else np.nan,
        "fnr": fn / (fn + tp) if (fn + tp) else np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def fit_lr(X, y, C, class_weight):
    model = LogisticRegression(C=C, class_weight=class_weight, penalty="l2",
        solver="lbfgs", max_iter=MAX_ITER, tol=TOL, random_state=SEED)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        t0 = time.perf_counter(); model.fit(X, y); fit_s = time.perf_counter() - t0
    conv = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    return model, fit_s, len(conv) == 0, " | ".join(str(w.message) for w in conv)


def evaluate(model, X, y):
    t0 = time.perf_counter()
    score = model.predict_proba(X)[:, 1]
    pred = (score >= 0.5).astype(np.int8)
    infer_s = time.perf_counter() - t0
    return metrics(y, pred, score), pred, score, infer_s


def load_arrays(pre_root, protocol):
    p = pre_root / protocol
    return {
        "X_train": np.load(p/"scaled"/"X_train.npy", mmap_mode="r"),
        "y_train": np.load(p/"y_train.npy", mmap_mode="r"),
        "X_validation": np.load(p/"scaled"/"X_validation.npy", mmap_mode="r"),
        "y_validation": np.load(p/"y_validation.npy", mmap_mode="r"),
        "X_test": np.load(p/"scaled"/"X_test.npy", mmap_mode="r"),
        "y_test": np.load(p/"y_test.npy", mmap_mode="r"),
    }


def internal_split(y):
    s = StratifiedShuffleSplit(n_splits=1, train_size=0.85, random_state=SEED)
    return next(s.split(np.zeros(len(y)), y))


def main():
    root = root_dir()
    pre = root/"datasets"/DATASET/"preprocessed"
    res = root/"datasets"/DATASET/"results"/"LR"
    models = root/"datasets"/DATASET/"artifacts"/"models"/"LR"
    res.mkdir(parents=True, exist_ok=True); models.mkdir(parents=True, exist_ok=True)
    log = get_logger(root/"logs"/DATASET/"05_train_lr.log")

    summary_rows, gap_rows = [], []

    for protocol in PROTOCOLS:
        a = load_arrays(pre, protocol)
        Xtr, ytr = a["X_train"], a["y_train"]
        Xthu, ythu = a["X_validation"], a["y_validation"]
        Xte, yte = a["X_test"], a["y_test"]
        pr = res/protocol; pm = models/protocol
        pr.mkdir(parents=True, exist_ok=True); pm.mkdir(parents=True, exist_ok=True)

        if protocol == "P1_random":
            Xfit, yfit = Xtr, ytr
            Xsel, ysel = Xthu, ythu
            selection_source = "frozen_validation"
        else:
            fit_idx, sel_idx = internal_split(np.asarray(ytr))
            Xfit, yfit = Xtr[fit_idx], ytr[fit_idx]
            Xsel, ysel = Xtr[sel_idx], ytr[sel_idx]
            selection_source = "internal_stratified_15pct_of_mon_wed"

        log.info("%s | selection=%s | fit=%s | selection_shape=%s",
                 protocol, selection_source, Xfit.shape, Xsel.shape)

        hpo_rows = []
        cid = 0
        for C in C_VALUES:
            for cw in CLASS_WEIGHTS:
                cid += 1
                model, fit_s, converged, warning_text = fit_lr(Xfit, yfit, C, cw)
                sm, _, _, _ = evaluate(model, Xsel, ysel)
                hpo_rows.append({"config_id": cid, "C": C,
                    "class_weight": "None" if cw is None else cw,
                    "selection_source": selection_source,
                    "selection_rows": len(ysel), "converged": converged,
                    "n_iter": int(np.max(model.n_iter_)), "fit_time_s": fit_s,
                    **{f"selection_{k}": v for k, v in sm.items()},
                    "convergence_warning": warning_text})
                log.info("%s | HPO %d/10 C=%s cw=%s | selection MCC=%.6f",
                         protocol, cid, C, cw, sm["mcc"])
                del model

        hpo = pd.DataFrame(hpo_rows)
        ranked = hpo.assign(_cw=hpo["class_weight"].map({"None":0,"balanced":1})).sort_values(
            ["selection_mcc","selection_pr_auc","selection_fnr","C","_cw"],
            ascending=[False,False,True,True,True])
        best = ranked.iloc[0]
        best_C = float(best["C"])
        best_cw = None if best["class_weight"] == "None" else str(best["class_weight"])
        sel_mcc = float(best["selection_mcc"])
        hpo.to_csv(pr/"hpo_results.csv", index=False)
        (pr/"selected_hyperparameters.json").write_text(json.dumps({
            "dataset":DATASET,"model":"LR","protocol":protocol,"C":best_C,
            "class_weight":best_cw,"selection_metric":"MCC",
            "selection_source":selection_source,"selection_seed":SEED,
            "threshold":0.5}, indent=2)+"\n", encoding="utf-8")

        if protocol == "P1_random":
            Xrefit = np.concatenate([np.asarray(Xtr,dtype=np.float32),
                                     np.asarray(Xthu,dtype=np.float32)], axis=0)
            yrefit = np.concatenate([np.asarray(ytr,dtype=np.int8),
                                     np.asarray(ythu,dtype=np.int8)], axis=0)
            refit_source = "train_plus_frozen_validation"
        else:
            Xrefit, yrefit = Xtr, ytr
            refit_source = "all_mon_wed_train"

        model, fit_s, converged, warning_text = fit_lr(Xrefit, yrefit, best_C, best_cw)
        thu_m, _, _, thu_s = evaluate(model, Xthu, ythu)
        test_m, test_pred, test_score, test_s = evaluate(model, Xte, yte)

        pd.DataFrame([{"dataset":DATASET,"model":"LR","protocol":protocol,
            "role":"frozen_validation" if protocol=="P1_random" else "OOD_validation_Thursday",
            **thu_m}]).to_csv(pr/"ood_validation_metrics.csv", index=False)
        pd.DataFrame([{"dataset":DATASET,"model":"LR","protocol":protocol,
            "C":best_C,"class_weight":"None" if best_cw is None else best_cw,
            "threshold":0.5,**test_m}]).to_csv(pr/"test_metrics.csv", index=False)
        np.savez_compressed(pr/"test_predictions.npz", y_true=np.asarray(yte,dtype=np.int8),
                            y_pred=test_pred, y_score=np.asarray(test_score,dtype=np.float32))
        model_path = pm/"model.joblib"; joblib.dump(model, model_path, compress=3)
        pd.DataFrame([{"dataset":DATASET,"model":"LR","protocol":protocol,
            "selection_source":selection_source,"final_refit_source":refit_source,
            "final_fit_time_s":fit_s,"thursday_inference_time_s":thu_s,
            "test_inference_time_s":test_s,"test_throughput_rows_s":len(yte)/test_s,
            "final_converged":converged,"final_n_iter":int(np.max(model.n_iter_)),
            "convergence_warning":warning_text,
            "model_size_mb":model_path.stat().st_size/(1024.0**2),
            "python_version":platform.python_version(),"numpy_version":np.__version__,
            "scikit_learn_version":sklearn.__version__}]).to_csv(pr/"predictive_trace.csv", index=False)

        summary_rows.append({"protocol":protocol,"selection_source":selection_source,
            "selected_C":best_C,"selected_class_weight":"None" if best_cw is None else best_cw,
            "selection_mcc":sel_mcc,"ood_validation_mcc":float(thu_m["mcc"]),
            "test_mcc":float(test_m["mcc"]),"test_f1":float(test_m["f1"]),
            "test_precision":float(test_m["precision"]),"test_recall":float(test_m["recall"]),
            "test_roc_auc":float(test_m["roc_auc"]),"test_pr_auc":float(test_m["pr_auc"]),
            "test_fpr":float(test_m["fpr"]),"test_fnr":float(test_m["fnr"])})
        gap_rows.append({"protocol":protocol,"selection_mcc":sel_mcc,
            "ood_validation_mcc":float(thu_m["mcc"]),"test_mcc":float(test_m["mcc"]),
            "selection_minus_test_mcc":sel_mcc-float(test_m["mcc"]),
            "ood_validation_minus_test_mcc":float(thu_m["mcc"])-float(test_m["mcc"])})

        log.info("%s | selected C=%s cw=%s | selection MCC=%.6f | Thursday MCC=%.6f | TEST MCC=%.6f",
                 protocol, best_C, best_cw, sel_mcc, thu_m["mcc"], test_m["mcc"])

    summary = pd.DataFrame(summary_rows); gaps = pd.DataFrame(gap_rows)
    summary.to_csv(res/"lr_protocol_summary.csv", index=False)
    gaps.to_csv(res/"lr_generalization_gap.csv", index=False)
    lines = [f"OpenIDSBench - {DATASET} - Step 05 LR v2","="*72,
        "P1: HPO on frozen validation; refit train+validation.",
        "P2/P3: HPO on internal stratified 15% of Monday-Wednesday; refit on all Monday-Wednesday.",
        "Thursday: OOD diagnostic only for P2/P3. Friday: final test.",""]
    for _,r in summary.iterrows():
        lines.append(f"{r.protocol}: selection_MCC={r.selection_mcc:.6f}, Thursday_MCC={r.ood_validation_mcc:.6f}, "
                     f"test_MCC={r.test_mcc:.6f}, F1={r.test_f1:.6f}, Recall={r.test_recall:.6f}, "
                     f"FPR={r.test_fpr:.6f}, FNR={r.test_fnr:.6f}")
    (res/"lr_summary.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(summary.to_string(index=False)); print(); print(gaps.to_string(index=False))

if __name__ == "__main__":
    main()
