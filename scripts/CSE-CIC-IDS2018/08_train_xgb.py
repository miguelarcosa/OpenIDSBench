
#!/usr/bin/env python3
from __future__ import annotations
from pathlib import Path
import argparse, gc, json, logging, math, time
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import t as student_t
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, matthews_corrcoef, precision_score,
    recall_score, roc_auc_score
)

DATASET="CSE-CIC-IDS2018"
MODEL="XGBoost"
N_ESTIMATORS=400
LEARNING_RATES=[0.05,0.1]
MAX_DEPTHS=[4,8]
MIN_CHILD_WEIGHTS=[1,5]
SUBSAMPLE=0.8
COLSAMPLE_BYTREE=0.8
TREE_METHOD="hist"
OBJECTIVE="binary:logistic"
HPO_SEED=0
FINAL_SEEDS=[0,42,1337,2026,9999]
THRESHOLD=0.5
N_JOBS=-1
DEFAULT_CHUNK_SIZE=250000
PROTOCOLS=["P1_random","P2_cross_day","P3_clean_cross_day"]

def project_root():
    p=Path(__file__).resolve().parents[2]
    if (p/"datasets").exists(): return p
    c=Path.cwd().resolve()
    if (c/"datasets").exists(): return c
    raise RuntimeError("Could not locate OpenIDSBench root")

def setup_logging(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    logger=logging.getLogger("cse_xgb"); logger.setLevel(logging.INFO); logger.handlers.clear()
    fmt=logging.Formatter("%(asctime)s | %(levelname)s | %(message)s",datefmt="%Y-%m-%d %H:%M:%S")
    sh=logging.StreamHandler(); sh.setFormatter(fmt); logger.addHandler(sh)
    fh=logging.FileHandler(path,mode="a",encoding="utf-8"); fh.setFormatter(fmt); logger.addHandler(fh)
    return logger

def frozen_config():
    return {
        "dataset":DATASET,"step":"08_train_xgb","model":MODEL,"xgboost_version":xgb.__version__,
        "n_estimators":N_ESTIMATORS,"learning_rate_grid":LEARNING_RATES,
        "max_depth_grid":MAX_DEPTHS,"min_child_weight_grid":MIN_CHILD_WEIGHTS,
        "scale_pos_weight_grid":["unity","train_neg_over_pos"],
        "subsample":SUBSAMPLE,"colsample_bytree":COLSAMPLE_BYTREE,
        "tree_method":TREE_METHOD,"objective":OBJECTIVE,"hpo_seed":HPO_SEED,
        "final_seeds":FINAL_SEEDS,"threshold":THRESHOLD,"selection_metric":"MCC",
        "n_jobs_predictive":N_JOBS
    }

def verify_or_write_config(path):
    cfg=frozen_config()
    if path.exists():
        old=json.loads(path.read_text(encoding="utf-8"))
        if old!=cfg: raise RuntimeError(f"Existing frozen configuration differs: {path}")
    else:
        path.write_text(json.dumps(cfg,indent=2),encoding="utf-8")

def load_xy(phase_dir, split):
    X=np.load(phase_dir/f"X_{split}.npy",mmap_mode="r")
    y=np.load(phase_dir/f"y_{split}.npy",mmap_mode="r")
    if X.ndim!=2 or y.ndim!=1 or X.shape[0]!=y.shape[0]:
        raise RuntimeError(f"Invalid shapes for {phase_dir}/{split}")
    return X,y

def build_model(seed,lr,depth,child,spw):
    return xgb.XGBClassifier(
        n_estimators=N_ESTIMATORS, learning_rate=float(lr), max_depth=int(depth),
        min_child_weight=float(child), scale_pos_weight=float(spw),
        subsample=SUBSAMPLE, colsample_bytree=COLSAMPLE_BYTREE,
        objective=OBJECTIVE, eval_metric="logloss", tree_method=TREE_METHOD,
        random_state=int(seed), n_jobs=N_JOBS, verbosity=0
    )

def predict_scores_chunked(model,X,chunk_size):
    s=np.empty(X.shape[0],dtype=np.float64)
    for a in range(0,X.shape[0],chunk_size):
        b=min(a+chunk_size,X.shape[0])
        s[a:b]=model.predict_proba(X[a:b])[:,1]
    return s

def compute_metrics(y_true,scores):
    y=np.asarray(y_true,dtype=np.int8)
    scores=np.asarray(scores,dtype=np.float64)
    pred=(scores>=THRESHOLD).astype(np.int8)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    fpr=fp/(tn+fp) if tn+fp else np.nan
    fnr=fn/(fn+tp) if fn+tp else np.nan
    spec=tn/(tn+fp) if tn+fp else np.nan
    try: roc=roc_auc_score(y,scores)
    except ValueError: roc=np.nan
    try: ap=average_precision_score(y,scores)
    except ValueError: ap=np.nan
    return {
        "TN":int(tn),"FP":int(fp),"FN":int(fn),"TP":int(tp),
        "accuracy":accuracy_score(y,pred),
        "precision":precision_score(y,pred,zero_division=0),
        "recall":recall_score(y,pred,zero_division=0),
        "specificity":spec,"f1":f1_score(y,pred,zero_division=0),
        "mcc":matthews_corrcoef(y,pred),
        "balanced_accuracy":balanced_accuracy_score(y,pred),
        "roc_auc":roc,"pr_auc":ap,"average_precision":ap,
        "fpr":fpr,"fnr":fnr,"threshold":THRESHOLD
    }

def append_checkpoint(path,row):
    new=pd.DataFrame([row])
    if path.exists():
        old=pd.read_csv(path,keep_default_na=False)
        new=pd.concat([old,new],ignore_index=True)
    new.to_csv(path,index=False)

def hpo_key_from_row(r):
    return (float(r["learning_rate"]),int(r["max_depth"]),float(r["min_child_weight"]),str(r["scale_pos_weight_mode"]))

def selection_phase(protocol,pre_dir,protocol_dir,logger,chunk_size):
    phase=pre_dir/protocol/"selection"
    Xtr,ytr=load_xy(phase,"train"); Xv,yv=load_xy(phase,"validation")
    neg=int(np.count_nonzero(np.asarray(ytr)==0)); pos=int(np.count_nonzero(np.asarray(ytr)==1))
    if pos==0: raise RuntimeError(f"{protocol}: no positive samples")
    ratio=neg/pos
    logger.info("%s | HPO selection train=%s validation=%s | neg/pos=%.6f",protocol,Xtr.shape,Xv.shape,ratio)
    ck=protocol_dir/"hpo_checkpoint.csv"
    completed=set()
    if ck.exists():
        d=pd.read_csv(ck,keep_default_na=False)
        completed={hpo_key_from_row(r) for _,r in d.iterrows()}
        logger.info("%s | resuming HPO: %d/16 completed",protocol,len(completed))
    i=0
    for lr in LEARNING_RATES:
        for depth in MAX_DEPTHS:
            for child in MIN_CHILD_WEIGHTS:
                for mode in ["unity","train_neg_over_pos"]:
                    i+=1
                    spw=1.0 if mode=="unity" else ratio
                    key=(float(lr),int(depth),float(child),mode)
                    if key in completed:
                        logger.info("%s | HPO %02d/16 | SKIP completed",protocol,i)
                        continue
                    logger.info("%s | HPO %02d/16 | lr=%s depth=%s child=%s spw=%s(%.6f)",protocol,i,lr,depth,child,mode,spw)
                    model=build_model(HPO_SEED,lr,depth,child,spw)
                    t0=time.perf_counter(); model.fit(Xtr,ytr); fit_s=time.perf_counter()-t0
                    scores=predict_scores_chunked(model,Xv,chunk_size); m=compute_metrics(yv,scores)
                    row={
                        "dataset":DATASET,"model":MODEL,"protocol":protocol,"hpo_seed":HPO_SEED,
                        "n_estimators":N_ESTIMATORS,"learning_rate":lr,"max_depth":depth,
                        "min_child_weight":child,"scale_pos_weight_mode":mode,"scale_pos_weight":spw,
                        "subsample":SUBSAMPLE,"colsample_bytree":COLSAMPLE_BYTREE,
                        "tree_method":TREE_METHOD,"n_train":Xtr.shape[0],"n_validation":Xv.shape[0],
                        "n_features":Xtr.shape[1],"fit_time_s_trace":fit_s,**m
                    }
                    append_checkpoint(ck,row); completed.add(key)
                    logger.info("%s | HPO %02d | MCC=%.6f F1=%.6f recall=%.6f FPR=%.6f FNR=%.6f | checkpoint saved",
                                protocol,i,m["mcc"],m["f1"],m["recall"],m["fpr"],m["fnr"])
                    del model,scores; gc.collect()
    del Xtr,ytr,Xv,yv; gc.collect()
    hpo=pd.read_csv(ck,keep_default_na=False)
    if len(hpo)!=16: raise RuntimeError(f"{protocol}: expected 16 HPO rows, found {len(hpo)}")
    tmp=hpo.copy()
    for c in ["mcc","f1","fnr","fpr","max_depth","learning_rate"]: tmp[c]=pd.to_numeric(tmp[c])
    tmp=tmp.sort_values(["mcc","f1","fnr","fpr","max_depth","learning_rate"],
                        ascending=[False,False,True,True,True,True],kind="stable")
    best=tmp.iloc[0].to_dict()
    logger.info("%s | SELECTED | lr=%s depth=%s child=%s spw=%s(%.6f) | validation MCC=%.6f",
                protocol,best["learning_rate"],int(best["max_depth"]),best["min_child_weight"],
                best["scale_pos_weight_mode"],float(best["scale_pos_weight"]),float(best["mcc"]))
    (protocol_dir/"selected_hyperparameters.json").write_text(json.dumps({
        "dataset":DATASET,"model":MODEL,"protocol":protocol,"hpo_seed":HPO_SEED,
        "n_estimators":N_ESTIMATORS,"learning_rate":float(best["learning_rate"]),
        "max_depth":int(best["max_depth"]),"min_child_weight":float(best["min_child_weight"]),
        "scale_pos_weight_mode":str(best["scale_pos_weight_mode"]),
        "scale_pos_weight":float(best["scale_pos_weight"]),"subsample":SUBSAMPLE,
        "colsample_bytree":COLSAMPLE_BYTREE,"tree_method":TREE_METHOD,
        "objective":OBJECTIVE,"validation_mcc":float(best["mcc"]),
        "decision_threshold":THRESHOLD
    },indent=2),encoding="utf-8")
    return hpo,best

def evaluate_split(model,phase,split,pred_path,chunk_size):
    X,y=load_xy(phase,split)
    scores=predict_scores_chunked(model,X,chunk_size); m=compute_metrics(y,scores)
    pred=(scores>=THRESHOLD).astype(np.int8)
    np.savez_compressed(pred_path,y_true=np.asarray(y,dtype=np.int8),y_pred=pred,y_score=scores.astype(np.float32))
    n=X.shape[0]
    del X,y,scores,pred; gc.collect()
    return m,n

def final_seed_complete(path,seed):
    if not path.exists(): return False
    d=pd.read_csv(path,keep_default_na=False)
    return int(seed) in set(pd.to_numeric(d["seed"]).astype(int).tolist())

def final_seeds_phase(protocol,pre_dir,protocol_dir,pred_dir,best,logger,chunk_size):
    phase=pre_dir/protocol/"final"; ck=protocol_dir/"final_seed_checkpoint.csv"
    lr=float(best["learning_rate"]); depth=int(best["max_depth"])
    child=float(best["min_child_weight"]); spw=float(best["scale_pos_weight"])
    mode=str(best["scale_pos_weight_mode"])
    for seed in FINAL_SEEDS:
        if final_seed_complete(ck,seed):
            logger.info("%s | final seed=%d | SKIP completed",protocol,seed); continue
        Xtr,ytr=load_xy(phase,"train")
        model=build_model(seed,lr,depth,child,spw)
        logger.info("%s | final seed=%d | refit n=%d features=%d",protocol,seed,Xtr.shape[0],Xtr.shape[1])
        t0=time.perf_counter(); model.fit(Xtr,ytr); fit_s=time.perf_counter()-t0
        row={"dataset":DATASET,"model":MODEL,"protocol":protocol,"seed":seed,
             "n_estimators":N_ESTIMATORS,"learning_rate":lr,"max_depth":depth,
             "min_child_weight":child,"scale_pos_weight_mode":mode,"scale_pos_weight":spw,
             "subsample":SUBSAMPLE,"colsample_bytree":COLSAMPLE_BYTREE,"tree_method":TREE_METHOD,
             "n_final_fit":Xtr.shape[0],"n_features":Xtr.shape[1],"fit_time_s_trace":fit_s}
        del Xtr,ytr; gc.collect()
        if protocol!="P1_random":
            om,on=evaluate_split(model,phase,"ood",pred_dir/f"{protocol}_seed{seed}_ood_predictions.npz",chunk_size)
            row.update({"ood_n":on,**{f"ood_{k}":v for k,v in om.items()}})
            logger.info("%s | seed=%d | OOD MCC=%.6f recall=%.6f FPR=%.6f FNR=%.6f",
                        protocol,seed,om["mcc"],om["recall"],om["fpr"],om["fnr"])
        tm,tn=evaluate_split(model,phase,"test",pred_dir/f"{protocol}_seed{seed}_test_predictions.npz",chunk_size)
        row.update({"test_n":tn,**{f"test_{k}":v for k,v in tm.items()}})
        append_checkpoint(ck,row)
        logger.info("%s | seed=%d | TEST MCC=%.6f F1=%.6f recall=%.6f FPR=%.6f FNR=%.6f | checkpoint saved",
                    protocol,seed,tm["mcc"],tm["f1"],tm["recall"],tm["fpr"],tm["fnr"])
        del model; gc.collect()
    df=pd.read_csv(ck,keep_default_na=False)
    seeds=sorted(pd.to_numeric(df["seed"]).astype(int).unique().tolist())
    if seeds!=sorted(FINAL_SEEDS): raise RuntimeError(f"{protocol}: incomplete final seeds {seeds}")
    return df

METRICS=["accuracy","precision","recall","specificity","f1","mcc","balanced_accuracy","roc_auc","pr_auc","average_precision","fpr","fnr"]

def mean_ci95(vals):
    x=np.asarray(vals,dtype=float); n=len(x); mean=float(np.mean(x))
    if n<=1: return mean,0.0,mean,mean
    std=float(np.std(x,ddof=1))
    half=float(student_t.ppf(0.975,df=n-1)*std/math.sqrt(n))
    return mean,std,mean-half,mean+half

def aggregate(protocol,df,prefix):
    row={"dataset":DATASET,"model":MODEL,"protocol":protocol,"n_seeds":len(df)}
    for m in METRICS:
        mean,std,lo,hi=mean_ci95(pd.to_numeric(df[f"{prefix}_{m}"]))
        row[f"{m}_mean"]=mean; row[f"{m}_std"]=std; row[f"{m}_ci95_low"]=lo; row[f"{m}_ci95_high"]=hi
    return row

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--chunk-size",type=int,default=DEFAULT_CHUNK_SIZE)
    args=ap.parse_args()
    root=project_root(); ds=root/"datasets"/DATASET; pre=ds/"preprocessed"; res=ds/"results"/"XGB"
    pred=res/"predictions"; log=root/"logs"/DATASET/"08_train_xgb.log"
    res.mkdir(parents=True,exist_ok=True); pred.mkdir(parents=True,exist_ok=True)
    if "STEP04_OK=True" not in (pre/"preprocessing_summary.txt").read_text(encoding="utf-8"):
        raise RuntimeError("Step 04 is not closed")
    verify_or_write_config(res/"frozen_run_config.json")
    logger=setup_logging(log)
    logger.info("="*78)
    logger.info("Starting/resuming CSE-CIC-IDS2018 XGBoost benchmark")
    logger.info("xgboost=%s | n_estimators=%d | tree_method=%s | HPO seed=%d | final seeds=%s | n_jobs=%d",
                xgb.__version__,N_ESTIMATORS,TREE_METHOD,HPO_SEED,FINAL_SEEDS,N_JOBS)
    wall=time.perf_counter()
    all_hpo=[]; selected=[]; all_seed=[]; test_rows=[]; ood_rows=[]; drop_rows=[]
    for protocol in PROTOCOLS:
        pdx=res/protocol; pdx.mkdir(parents=True,exist_ok=True)
        logger.info("Protocol: %s",protocol)
        hpo,best=selection_phase(protocol,pre,pdx,logger,args.chunk_size); all_hpo.append(hpo)
        selected.append({
            "dataset":DATASET,"model":MODEL,"protocol":protocol,"hpo_seed":HPO_SEED,
            "n_estimators":N_ESTIMATORS,"learning_rate":float(best["learning_rate"]),
            "max_depth":int(best["max_depth"]),"min_child_weight":float(best["min_child_weight"]),
            "scale_pos_weight_mode":str(best["scale_pos_weight_mode"]),
            "scale_pos_weight":float(best["scale_pos_weight"]),
            "subsample":SUBSAMPLE,"colsample_bytree":COLSAMPLE_BYTREE,"tree_method":TREE_METHOD,
            "validation_mcc":float(best["mcc"]),"validation_f1":float(best["f1"]),
            "validation_precision":float(best["precision"]),"validation_recall":float(best["recall"]),
            "validation_fpr":float(best["fpr"]),"validation_fnr":float(best["fnr"]),
            "validation_roc_auc":float(best["roc_auc"]),"validation_pr_auc":float(best["pr_auc"]),
            "decision_threshold":THRESHOLD
        })
        sdf=final_seeds_phase(protocol,pre,pdx,pred,best,logger,args.chunk_size); all_seed.append(sdf)
        ta=aggregate(protocol,sdf,"test"); test_rows.append(ta)
        if protocol!="P1_random":
            oa=aggregate(protocol,sdf,"ood"); ood_rows.append(oa); om=oa["mcc_mean"]
        else: om=np.nan
        drop_rows.append({"protocol":protocol,"selection_mcc_seed0":float(best["mcc"]),
                          "ood_validation_mcc_mean":om,"test_mcc_mean":ta["mcc_mean"],
                          "selection_minus_test_mcc":float(best["mcc"])-ta["mcc_mean"],
                          "ood_validation_minus_test_mcc":(om-ta["mcc_mean"]) if protocol!="P1_random" else np.nan})
    hpo_all=pd.concat(all_hpo,ignore_index=True); sel=pd.DataFrame(selected)
    seeds=pd.concat(all_seed,ignore_index=True); test=pd.DataFrame(test_rows); ood=pd.DataFrame(ood_rows); drop=pd.DataFrame(drop_rows)
    hpo_all.to_csv(res/"validation_search_results.csv",index=False)
    sel.to_csv(res/"selected_hyperparameters.csv",index=False)
    seeds.to_csv(res/"seed_results.csv",index=False)
    test.to_csv(res/"aggregate_results.csv",index=False)
    ood.to_csv(res/"ood_aggregate_results.csv",index=False)
    drop.to_csv(res/"selection_to_test_drop.csv",index=False)
    elapsed=time.perf_counter()-wall
    lines=[
        "OpenIDSBench - CSE-CIC-IDS2018 - Step 08 XGBoost","="*78,
        f"xgboost_version={xgb.__version__}",f"n_estimators={N_ESTIMATORS}",
        f"subsample={SUBSAMPLE}",f"colsample_bytree={COLSAMPLE_BYTREE}",f"tree_method={TREE_METHOD}",
        f"HPO seed={HPO_SEED}",f"Final seeds={FINAL_SEEDS}",
        "HPO checkpoints: enabled after every configuration",
        "Final-seed checkpoints: enabled after every seed",
        "P1: HPO on frozen random validation; refit train+validation.",
        "P2/P3: HPO on internal stratified 15% of training block; refit on all training block.",
        "OOD: diagnostic only for P2/P3; never used for HPO.",""
    ]
    for _,s in sel.iterrows():
        a=test.loc[test.protocol==s.protocol].iloc[0]
        lines.append(
            f"{s.protocol}: lr={s.learning_rate}, depth={int(s.max_depth)}, child={s.min_child_weight}, "
            f"spw={s.scale_pos_weight_mode}({s.scale_pos_weight:.6f}), "
            f"selection_MCC(seed0)={s.validation_mcc:.6f}, test_MCC(mean)={a.mcc_mean:.6f}, "
            f"CI95=[{a.mcc_ci95_low:.6f}, {a.mcc_ci95_high:.6f}], Recall={a.recall_mean:.6f}, "
            f"FPR={a.fpr_mean:.6f}, FNR={a.fnr_mean:.6f}"
        )
    lines+=["","OOD DIAGNOSTIC (mean over final seeds)"]
    for _,r in ood.iterrows():
        lines.append(f"{r.protocol}: MCC={r.mcc_mean:.6f}, Recall={r.recall_mean:.6f}, FPR={r.fpr_mean:.6f}, FNR={r.fnr_mean:.6f}")
    lines+=["","NOTE:","- pr_auc is computed with sklearn.average_precision_score.",
            "- Predictive training uses n_jobs=-1.","- Final controlled operational benchmarking is separate.",
            "- P2/P3 selection-to-test differences reflect source/day/attack-family shift, not pure IID generalization gaps.",
            "",f"Current invocation wall time seconds: {elapsed:.3f}","STEP08_XGB_OK=True"]
    (res/"xgb_summary.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    logger.info("XGBoost experiment completed successfully.")
    logger.info("Current invocation wall time: %.3f s",elapsed)
    print("XGBoost - selected hyperparameters"); print(sel.to_string(index=False))
    print(); print("XGBoost - final 5-seed aggregate test results")
    print(test[["protocol","mcc_mean","mcc_std","mcc_ci95_low","mcc_ci95_high","f1_mean","precision_mean",
                "recall_mean","roc_auc_mean","average_precision_mean","fpr_mean","fnr_mean"]].to_string(index=False))
    print(); print("STEP08_XGB_OK=True")

if __name__=="__main__":
    main()
