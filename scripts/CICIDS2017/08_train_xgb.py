
#!/usr/bin/env python3
from __future__ import annotations
import json, logging, math, platform, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import xgboost
from scipy.stats import t
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, matthews_corrcoef, precision_score,
    recall_score, roc_auc_score
)
from sklearn.model_selection import StratifiedShuffleSplit
from xgboost import XGBClassifier

DATASET = "CICIDS2017"
PROTOCOLS = ["P1_random", "P2_cross_day", "P3_clean_cross_day"]
N_ESTIMATORS = 400
SUBSAMPLE = 0.8
COLSAMPLE_BYTREE = 0.8
LEARNING_RATES = [0.05, 0.1]
MAX_DEPTHS = [4, 8]
MIN_CHILD_WEIGHTS = [1, 5]
HPO_SEED = 0
FINAL_SEEDS = [0, 42, 1337, 2026, 9999]
N_JOBS = -1

def root_dir():
    p = Path(__file__).resolve().parents[2]
    return p if (p / "datasets").exists() else Path.cwd().resolve()

def setup_logger(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger("openidsbench.cicids2017.xgb")
    lg.setLevel(logging.INFO); lg.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(path, mode="w", encoding="utf-8"); fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt)
    lg.addHandler(fh); lg.addHandler(sh)
    return lg

def load_protocol(pre_root, protocol):
    p = pre_root / protocol
    return {
        "X_train": np.load(p/"unscaled"/"X_train.npy", mmap_mode="r"),
        "y_train": np.load(p/"y_train.npy", mmap_mode="r"),
        "X_validation": np.load(p/"unscaled"/"X_validation.npy", mmap_mode="r"),
        "y_validation": np.load(p/"y_validation.npy", mmap_mode="r"),
        "X_test": np.load(p/"unscaled"/"X_test.npy", mmap_mode="r"),
        "y_test": np.load(p/"y_test.npy", mmap_mode="r"),
    }

def internal_selection_indices(y):
    s = StratifiedShuffleSplit(n_splits=1, train_size=0.85, random_state=HPO_SEED)
    return next(s.split(np.zeros(len(y)), y))

def neg_over_pos(y):
    y = np.asarray(y)
    neg, pos = int((y==0).sum()), int((y==1).sum())
    if pos == 0: raise RuntimeError("No positive class in fitting set.")
    return neg / pos

def metrics(y_true, y_pred, y_score):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
        "fpr": fp/(fp+tn) if (fp+tn) else np.nan,
        "fnr": fn/(fn+tp) if (fn+tp) else np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
    }

def make_model(seed, learning_rate, max_depth, min_child_weight, scale_pos_weight):
    return XGBClassifier(
        n_estimators=N_ESTIMATORS,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_child_weight=min_child_weight,
        subsample=SUBSAMPLE,
        colsample_bytree=COLSAMPLE_BYTREE,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=seed,
        n_jobs=N_JOBS,
        verbosity=0,
    )

def evaluate(model, X, y):
    t0 = time.perf_counter()
    score = model.predict_proba(X)[:,1]
    pred = (score >= 0.5).astype(np.int8)
    return metrics(y, pred, score), pred, score, time.perf_counter()-t0

def count_nodes(node):
    return 1 + sum(count_nodes(c) for c in node.get("children", []))

def model_complexity(model):
    dumps = model.get_booster().get_dump(dump_format="json")
    counts = [count_nodes(json.loads(s)) for s in dumps]
    return {
        "boosted_trees": len(counts),
        "total_nodes": int(np.sum(counts)),
        "mean_nodes_per_tree": float(np.mean(counts)),
        "max_nodes_per_tree": int(np.max(counts)),
    }

def aggregate_seed_metrics(df):
    cols = ["accuracy","balanced_accuracy","precision","recall","f1","mcc","roc_auc","pr_auc","fpr","fnr"]
    n = len(df); tcrit = t.ppf(0.975, n-1)
    rows=[]
    for c in cols:
        vals = df[c].astype(float).to_numpy()
        mean=float(np.mean(vals)); std=float(np.std(vals, ddof=1)); half=tcrit*std/math.sqrt(n)
        rows.append({"metric":c,"n_seeds":n,"mean":mean,"std":std,"ci95_low":mean-half,"ci95_high":mean+half})
    return pd.DataFrame(rows)

def aggregate_complexity(df):
    rows=[]
    for c in ["total_nodes","mean_nodes_per_tree","max_nodes_per_tree","model_size_mb","fit_time_s","test_inference_time_s"]:
        vals=df[c].astype(float).to_numpy()
        rows.append({"metric":c,"n_seeds":len(vals),"mean":float(np.mean(vals)),"std":float(np.std(vals,ddof=1)),"min":float(np.min(vals)),"max":float(np.max(vals))})
    return pd.DataFrame(rows)

def main():
    root = root_dir()
    pre_root = root/"datasets"/DATASET/"preprocessed"
    res_root = root/"datasets"/DATASET/"results"/"XGB"
    model_root = root/"datasets"/DATASET/"artifacts"/"models"/"XGB"
    log = setup_logger(root/"logs"/DATASET/"08_train_xgb.log")
    res_root.mkdir(parents=True, exist_ok=True); model_root.mkdir(parents=True, exist_ok=True)
    summary_rows=[]; gap_rows=[]
    total_configs = 16

    for protocol in PROTOCOLS:
        a=load_protocol(pre_root, protocol)
        Xtr,ytr=a["X_train"],a["y_train"]
        Xood,yood=a["X_validation"],a["y_validation"]
        Xte,yte=a["X_test"],a["y_test"]
        pr=res_root/protocol; pm=model_root/protocol
        pr.mkdir(parents=True, exist_ok=True); pm.mkdir(parents=True, exist_ok=True)

        if protocol=="P1_random":
            Xfit,yfit,Xsel,ysel=Xtr,ytr,Xood,yood
            selection_source="frozen_validation"
        else:
            fit_idx,sel_idx=internal_selection_indices(np.asarray(ytr))
            Xfit,yfit=Xtr[fit_idx],ytr[fit_idx]
            Xsel,ysel=Xtr[sel_idx],ytr[sel_idx]
            selection_source="internal_stratified_15pct_of_mon_wed"

        ratio=float(neg_over_pos(yfit))
        log.info("%s | selection=%s | fit=%s | selection_shape=%s | train_neg_over_pos=%.9f",
                 protocol, selection_source, Xfit.shape, Xsel.shape, ratio)

        hpo=[]; config_id=0
        for lr in LEARNING_RATES:
            for depth in MAX_DEPTHS:
                for child in MIN_CHILD_WEIGHTS:
                    for mode,spw in [("unity",1.0),("train_neg_over_pos",ratio)]:
                        config_id+=1
                        model=make_model(HPO_SEED,lr,depth,child,spw)
                        t0=time.perf_counter(); model.fit(Xfit,yfit); fit_s=time.perf_counter()-t0
                        mm,_,_,_=evaluate(model,Xsel,ysel)
                        comp=model_complexity(model)
                        hpo.append({
                            "config_id":config_id,"seed":HPO_SEED,"n_estimators":N_ESTIMATORS,
                            "learning_rate":lr,"max_depth":depth,"min_child_weight":child,
                            "subsample":SUBSAMPLE,"colsample_bytree":COLSAMPLE_BYTREE,
                            "scale_pos_weight_mode":mode,"scale_pos_weight":spw,
                            "selection_source":selection_source,"selection_rows":len(ysel),
                            "fit_time_s":fit_s, **comp,
                            **{f"selection_{k}":v for k,v in mm.items()}
                        })
                        log.info("%s | HPO %02d/%02d | lr=%.2f depth=%d child=%d spw=%s(%.6f) | MCC=%.6f",
                                 protocol,config_id,total_configs,lr,depth,child,mode,spw,mm["mcc"])
                        del model

        hpo_df=pd.DataFrame(hpo)
        ranked=hpo_df.assign(_spw_order=hpo_df["scale_pos_weight_mode"].map({"unity":0,"train_neg_over_pos":1}))
        ranked=ranked.sort_values(
            ["selection_mcc","selection_pr_auc","selection_fnr","total_nodes","max_depth","min_child_weight","learning_rate","_spw_order"],
            ascending=[False,False,True,True,True,True,True,True]
        )
        best=ranked.iloc[0]
        best_lr=float(best["learning_rate"]); best_depth=int(best["max_depth"]); best_child=int(best["min_child_weight"])
        best_mode=str(best["scale_pos_weight_mode"]); best_spw=float(best["scale_pos_weight"])
        sel_metrics={k.replace("selection_","",1):best[k] for k in best.index if k.startswith("selection_")}

        hpo_df.to_csv(pr/"hpo_results.csv", index=False)
        pd.DataFrame([sel_metrics]).to_csv(pr/"selection_validation_metrics.csv", index=False)
        (pr/"selected_hyperparameters.json").write_text(json.dumps({
            "dataset":DATASET,"model":"XGBClassifier","protocol":protocol,
            "n_estimators":N_ESTIMATORS,"learning_rate":best_lr,"max_depth":best_depth,
            "min_child_weight":best_child,"subsample":SUBSAMPLE,"colsample_bytree":COLSAMPLE_BYTREE,
            "scale_pos_weight_mode":best_mode,"scale_pos_weight":best_spw,
            "objective":"binary:logistic","eval_metric":"logloss","tree_method":"hist",
            "hpo_seed":HPO_SEED,"final_seeds":FINAL_SEEDS,
            "selection_metric":"MCC","selection_source":selection_source,"n_jobs_predictive":N_JOBS
        }, indent=2)+"\n", encoding="utf-8")

        log.info("%s | selected lr=%.2f depth=%d child=%d spw=%s(%.6f) | selection MCC=%.6f",
                 protocol,best_lr,best_depth,best_child,best_mode,best_spw,sel_metrics["mcc"])

        if protocol=="P1_random":
            Xrefit=np.concatenate([np.asarray(Xtr,dtype=np.float32),np.asarray(Xood,dtype=np.float32)],axis=0)
            yrefit=np.concatenate([np.asarray(ytr,dtype=np.int8),np.asarray(yood,dtype=np.int8)],axis=0)
            refit_source="train_plus_frozen_validation"
        else:
            Xrefit,yrefit=Xtr,ytr
            refit_source="all_mon_wed_train"

        seed_rows=[]; ood_rows=[]
        for seed in FINAL_SEEDS:
            log.info("%s | final seed=%d", protocol, seed)
            model=make_model(seed,best_lr,best_depth,best_child,best_spw)
            t0=time.perf_counter(); model.fit(Xrefit,yrefit); fit_s=time.perf_counter()-t0
            ood_metrics,_,_,ood_time=evaluate(model,Xood,yood)
            test_metrics,test_pred,test_score,test_time=evaluate(model,Xte,yte)
            model_path=pm/f"model_seed{seed}.json"; model.save_model(model_path)
            comp=model_complexity(model)
            seed_rows.append({
                "seed":seed, **test_metrics, "fit_time_s":fit_s,
                "test_inference_time_s":test_time,"test_throughput_rows_s":len(yte)/test_time,
                **comp,"model_size_mb":model_path.stat().st_size/(1024.0**2)
            })
            ood_rows.append({"seed":seed,**ood_metrics,"ood_inference_time_s":ood_time})
            if seed==HPO_SEED:
                np.savez_compressed(pr/"test_predictions_seed0.npz",
                                    y_true=np.asarray(yte,dtype=np.int8),
                                    y_pred=test_pred,
                                    y_score=np.asarray(test_score,dtype=np.float32))
                pd.DataFrame([{"dataset":DATASET,"model":"XGB","protocol":protocol,"seed":seed,**test_metrics}]).to_csv(pr/"test_metrics_seed0.csv",index=False)
            del model,test_pred,test_score

        seed_df=pd.DataFrame(seed_rows); ood_df=pd.DataFrame(ood_rows)
        seed_df.to_csv(pr/"test_metrics_by_seed.csv",index=False)
        ood_df.to_csv(pr/"ood_validation_metrics_by_seed.csv",index=False)
        agg=aggregate_seed_metrics(seed_df); agg.to_csv(pr/"test_metrics_aggregate.csv",index=False)
        aggregate_complexity(seed_df).to_csv(pr/"complexity_aggregate.csv",index=False)
        lookup={r["metric"]:r for _,r in agg.iterrows()}
        mcc=lookup["mcc"]; ood_mean=float(ood_df["mcc"].mean()); ood_std=float(ood_df["mcc"].std(ddof=1))

        summary_rows.append({
            "protocol":protocol,"selection_source":selection_source,"n_estimators":N_ESTIMATORS,
            "learning_rate":best_lr,"max_depth":best_depth,"min_child_weight":best_child,
            "subsample":SUBSAMPLE,"colsample_bytree":COLSAMPLE_BYTREE,
            "scale_pos_weight_mode":best_mode,"scale_pos_weight":best_spw,
            "selection_mcc_seed0":float(sel_metrics["mcc"]),
            "ood_validation_mcc_mean":ood_mean,"ood_validation_mcc_std":ood_std,
            "test_mcc_mean":float(mcc["mean"]),"test_mcc_std":float(mcc["std"]),
            "test_mcc_ci95_low":float(mcc["ci95_low"]),"test_mcc_ci95_high":float(mcc["ci95_high"]),
            "test_f1_mean":float(lookup["f1"]["mean"]),
            "test_precision_mean":float(lookup["precision"]["mean"]),
            "test_recall_mean":float(lookup["recall"]["mean"]),
            "test_roc_auc_mean":float(lookup["roc_auc"]["mean"]),
            "test_pr_auc_mean":float(lookup["pr_auc"]["mean"]),
            "test_fpr_mean":float(lookup["fpr"]["mean"]),
            "test_fnr_mean":float(lookup["fnr"]["mean"]),
            "total_nodes_mean":float(seed_df["total_nodes"].mean()),
            "model_size_mb_mean":float(seed_df["model_size_mb"].mean()),
            "final_refit_source":refit_source,
        })
        gap_rows.append({
            "protocol":protocol,"selection_mcc_seed0":float(sel_metrics["mcc"]),
            "ood_validation_mcc_mean":ood_mean,"test_mcc_mean":float(mcc["mean"]),
            "selection_minus_test_mcc":float(sel_metrics["mcc"]-mcc["mean"]),
            "ood_validation_minus_test_mcc":float(ood_mean-mcc["mean"]),
        })
        log.info("%s | FINAL mean TEST MCC=%.6f std=%.6f CI95=[%.6f, %.6f] | OOD mean MCC=%.6f",
                 protocol,mcc["mean"],mcc["std"],mcc["ci95_low"],mcc["ci95_high"],ood_mean)

        if protocol=="P1_random":
            del Xrefit,yrefit
        else:
            del Xfit,yfit,Xsel,ysel

    summary=pd.DataFrame(summary_rows); gaps=pd.DataFrame(gap_rows)
    summary.to_csv(res_root/"xgb_protocol_summary.csv",index=False)
    gaps.to_csv(res_root/"xgb_generalization_gap.csv",index=False)

    lines=[
        f"OpenIDSBench - {DATASET} - Step 08 XGBoost",
        "="*78,
        f"n_estimators={N_ESTIMATORS}",
        f"subsample={SUBSAMPLE}",
        f"colsample_bytree={COLSAMPLE_BYTREE}",
        f"HPO seed={HPO_SEED}",
        f"Final seeds={FINAL_SEEDS}",
        "P1: HPO on frozen random validation; refit train+validation.",
        "P2/P3: HPO on internal stratified 15% of Monday-Wednesday; refit on all Monday-Wednesday.",
        "Thursday: OOD diagnostic only for P2/P3. Friday: final test.",
        ""
    ]
    for _,r in summary.iterrows():
        lines.append(
            f"{r['protocol']}: lr={r['learning_rate']}, depth={r['max_depth']}, child={r['min_child_weight']}, "
            f"spw={r['scale_pos_weight_mode']}({r['scale_pos_weight']:.6f}), "
            f"selection_MCC(seed0)={r['selection_mcc_seed0']:.6f}, "
            f"OOD_MCC(mean)={r['ood_validation_mcc_mean']:.6f}, "
            f"test_MCC(mean)={r['test_mcc_mean']:.6f}, "
            f"CI95=[{r['test_mcc_ci95_low']:.6f}, {r['test_mcc_ci95_high']:.6f}], "
            f"Recall={r['test_recall_mean']:.6f}, FPR={r['test_fpr_mean']:.6f}, FNR={r['test_fnr_mean']:.6f}"
        )
    (res_root/"xgb_summary.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    pd.DataFrame([{
        "python_version":platform.python_version(),"numpy_version":np.__version__,
        "pandas_version":pd.__version__,"scikit_learn_version":sklearn.__version__,
        "xgboost_version":xgboost.__version__
    }]).to_csv(res_root/"software_versions.csv",index=False)

    print(summary.to_string(index=False))
    print()
    print(gaps.to_string(index=False))

if __name__ == "__main__":
    main()
