#!/usr/bin/env python3
"""OpenIDSBench - CSE-CIC-IDS2018 - Step 04: leakage-safe preprocessing.

P1 selection: fit on frozen train, validate on frozen validation.
P1 final: refit on train+validation, evaluate on test.
P2/P3 selection: exact stratified 85/15 split inside frozen train, seed 0.
P2/P3 final: refit on all frozen train; OOD and test remain untouched.

Stored X matrices are median-imputed, unscaled float32. StandardScaler parameters
are stored separately for LR/MLP; tree models use unscaled matrices.
"""
from __future__ import annotations

import argparse, json, shutil, time
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap
from sklearn.preprocessing import StandardScaler

DATASET = "CSE-CIC-IDS2018"
LABEL = "Label"
SEED = 0
CHUNK = 100_000
INTERNAL_TRAIN_FRAC = 0.85


def root_dir() -> Path:
    c = Path(__file__).resolve().parents[2]
    if (c / "datasets").exists():
        return c
    c = Path.cwd().resolve()
    if (c / "datasets").exists():
        return c
    raise RuntimeError("OpenIDSBench root not found")


def y_binary(s: pd.Series) -> np.ndarray:
    x = s.astype("string").str.strip()
    if x.isna().any():
        raise RuntimeError("Missing labels found")
    return (x.str.casefold() != "benign").astype("int8").to_numpy()


def x_numeric(df: pd.DataFrame, features: list[str]) -> np.ndarray:
    out = np.empty((len(df), len(features)), dtype=np.float64)
    for j, col in enumerate(features):
        a = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
        a[np.isinf(a)] = np.nan
        out[:, j] = a
    return out


def line_rows(path: Path) -> int:
    n = 0
    with path.open("rb", buffering=16 * 1024 * 1024) as f:
        for _ in f:
            n += 1
    return max(n - 1, 0)


def count_labels(path: Path, chunk: int) -> tuple[int, int]:
    n0 = n1 = 0
    for df in pd.read_csv(path, usecols=[LABEL], chunksize=chunk, low_memory=False):
        y = y_binary(df[LABEL])
        n0 += int((y == 0).sum()); n1 += int((y == 1).sum())
    return n0, n1


def assignments(n0: int, n1: int) -> tuple[np.ndarray, np.ndarray, dict]:
    rng = np.random.default_rng(SEED)
    def one(n):
        nt = int(round(INTERNAL_TRAIN_FRAC * n))
        a = np.ones(n, dtype=np.int8); a[:nt] = 0; rng.shuffle(a)
        return a, nt, n - nt
    a0, t0, v0 = one(n0); a1, t1, v1 = one(n1)
    return a0, a1, {"train_benign": t0, "val_benign": v0,
                    "train_attack": t1, "val_attack": v1}


def raw_from_paths(paths: list[Path], features: list[str], x_path: Path, y_path: Path, chunk: int) -> dict:
    n = sum(line_rows(p) for p in paths)
    X = open_memmap(x_path, mode="w+", dtype=np.float64, shape=(n, len(features)))
    Y = open_memmap(y_path, mode="w+", dtype=np.int8, shape=(n,))
    pos = b = a = 0
    use = features + [LABEL]
    for p in paths:
        for df in pd.read_csv(p, usecols=use, chunksize=chunk, low_memory=False):
            x = x_numeric(df, features); y = y_binary(df[LABEL]); end = pos + len(df)
            X[pos:end] = x; Y[pos:end] = y; pos = end
            b += int((y == 0).sum()); a += int((y == 1).sum())
    X.flush(); Y.flush(); del X, Y
    if pos != n: raise RuntimeError(f"row mismatch {pos}!={n}")
    return {"rows": n, "benign": b, "attack": a}


def raw_internal_split(path: Path, features: list[str], tx: Path, ty: Path, vx: Path, vy: Path, chunk: int) -> dict:
    n0, n1 = count_labels(path, chunk); a0, a1, m = assignments(n0, n1)
    nt = m["train_benign"] + m["train_attack"]; nv = m["val_benign"] + m["val_attack"]
    TX = open_memmap(tx, mode="w+", dtype=np.float64, shape=(nt, len(features)))
    TY = open_memmap(ty, mode="w+", dtype=np.int8, shape=(nt,))
    VX = open_memmap(vx, mode="w+", dtype=np.float64, shape=(nv, len(features)))
    VY = open_memmap(vy, mode="w+", dtype=np.int8, shape=(nv,))
    p0 = p1 = pt = pv = 0
    use = features + [LABEL]
    for df in pd.read_csv(path, usecols=use, chunksize=chunk, low_memory=False):
        x = x_numeric(df, features); y = y_binary(df[LABEL]); mem = np.empty(len(df), dtype=np.int8)
        i0 = np.flatnonzero(y == 0); i1 = np.flatnonzero(y == 1)
        mem[i0] = a0[p0:p0+len(i0)]; mem[i1] = a1[p1:p1+len(i1)]
        p0 += len(i0); p1 += len(i1)
        mt = mem == 0; mv = ~mt
        if mt.any():
            z = int(mt.sum()); TX[pt:pt+z] = x[mt]; TY[pt:pt+z] = y[mt]; pt += z
        if mv.any():
            z = int(mv.sum()); VX[pv:pv+z] = x[mv]; VY[pv:pv+z] = y[mv]; pv += z
    TX.flush(); TY.flush(); VX.flush(); VY.flush(); del TX, TY, VX, VY
    if (p0,p1,pt,pv)!=(n0,n1,nt,nv): raise RuntimeError("internal split invariant failed")
    return {**m, "rows_train": nt, "rows_validation": nv, "seed": SEED, "train_fraction": INTERNAL_TRAIN_FRAC}


def fit_transform_train(raw_path: Path, out_path: Path, features: list[str], chunk: int) -> dict:
    raw = np.load(raw_path, mmap_mode="r"); n, p = raw.shape
    mn = np.full(p, np.inf); mx = np.full(p, -np.inf); cnt = np.zeros(p, dtype=np.int64); miss = np.zeros(p, dtype=np.int64)
    for s in range(0, n, chunk):
        a = np.asarray(raw[s:min(s+chunk,n)], dtype=np.float64)
        miss += np.isnan(a).sum(axis=0)
        for j in range(p):
            f = a[:,j][np.isfinite(a[:,j])]
            if f.size:
                cnt[j] += f.size; mn[j] = min(mn[j], float(f.min())); mx[j] = max(mx[j], float(f.max()))
    all_missing = cnt == 0; constant = (~all_missing) & (mn == mx); keep = np.flatnonzero(~(all_missing|constant))
    med = np.array([float(np.nanmedian(raw[:,j])) for j in keep], dtype=np.float64)
    if not np.isfinite(med).all(): raise RuntimeError("non-finite train median")
    out = open_memmap(out_path, mode="w+", dtype=np.float32, shape=(n, len(keep)))
    scaler = StandardScaler()
    for s in range(0, n, chunk):
        e = min(s+chunk,n); a = np.asarray(raw[s:e, keep], dtype=np.float64).copy()
        rr,cc = np.where(np.isnan(a));
        if len(rr): a[rr,cc] = med[cc]
        if not np.isfinite(a).all(): raise RuntimeError("non-finite after train imputation")
        scaler.partial_fit(a); out[s:e] = a.astype(np.float32)
    out.flush(); del out, raw
    return {"keep": keep, "medians": med, "mean": scaler.mean_, "scale": scaler.scale_, "var": scaler.var_,
            "missing": miss, "kept_features": [features[i] for i in keep],
            "dropped_constant": [features[i] for i in np.flatnonzero(constant)],
            "dropped_all_missing": [features[i] for i in np.flatnonzero(all_missing)], "fit_rows": n}


def transform_raw(raw_path: Path, out_path: Path, prep: dict, chunk: int):
    raw = np.load(raw_path, mmap_mode="r"); n = raw.shape[0]; keep = prep["keep"]; med = prep["medians"]
    out = open_memmap(out_path, mode="w+", dtype=np.float32, shape=(n,len(keep)))
    for s in range(0,n,chunk):
        e=min(s+chunk,n); a=np.asarray(raw[s:e,keep],dtype=np.float64).copy(); rr,cc=np.where(np.isnan(a))
        if len(rr): a[rr,cc]=med[cc]
        if not np.isfinite(a).all(): raise RuntimeError("non-finite eval raw")
        out[s:e]=a.astype(np.float32)
    out.flush(); del out, raw


def transform_csv(paths: list[Path], features: list[str], x_path: Path, y_path: Path, prep: dict, chunk: int) -> dict:
    n=sum(line_rows(p) for p in paths); keep=prep["keep"]; med=prep["medians"]
    X=open_memmap(x_path,mode="w+",dtype=np.float32,shape=(n,len(keep))); Y=open_memmap(y_path,mode="w+",dtype=np.int8,shape=(n,))
    pos=b=a=0; use=features+[LABEL]
    for p in paths:
        for df in pd.read_csv(p,usecols=use,chunksize=chunk,low_memory=False):
            x=x_numeric(df,features)[:,keep]; y=y_binary(df[LABEL]); rr,cc=np.where(np.isnan(x))
            if len(rr): x[rr,cc]=med[cc]
            if not np.isfinite(x).all(): raise RuntimeError(f"non-finite eval {p}")
            e=pos+len(df); X[pos:e]=x.astype(np.float32); Y[pos:e]=y; pos=e
            b+=int((y==0).sum()); a+=int((y==1).sum())
    X.flush(); Y.flush(); del X,Y
    if pos!=n: raise RuntimeError("eval row mismatch")
    return {"rows":n,"benign":b,"attack":a}


def copy_y(src: Path, dst: Path):
    y=np.load(src,mmap_mode="r"); out=open_memmap(dst,mode="w+",dtype=np.int8,shape=y.shape); out[:]=y[:]; out.flush(); del out,y


def save_prep(d: Path, prep: dict, manifest: dict):
    np.savez(d/"preprocessor.npz", keep_idx=prep["keep"].astype(np.int64), medians=prep["medians"],
             scaler_mean=prep["mean"], scaler_scale=prep["scale"], scaler_var=prep["var"], missing_count_input=prep["missing"])
    m={**manifest,"input_feature_count":78,"output_feature_count":len(prep["keep"]),"kept_features":prep["kept_features"],
       "dropped_constant":prep["dropped_constant"],"dropped_all_missing":prep["dropped_all_missing"],
       "stored_X":"median-imputed unscaled float32","scaler":"train-only StandardScaler parameters in preprocessor.npz"}
    (d/"preprocessor_manifest.json").write_text(json.dumps(m,indent=2),encoding="utf-8")


def selection_p1(pdir:Path, odir:Path, f:list[str], chunk:int)->dict:
    d=odir/"selection"; shutil.rmtree(d,ignore_errors=True); d.mkdir(parents=True)
    rx,ry=d/"_raw_train.npy",d/"_raw_y.npy"; tm=raw_from_paths([pdir/"train.csv"],f,rx,ry,chunk)
    prep=fit_transform_train(rx,d/"X_train.npy",f,chunk); copy_y(ry,d/"y_train.npy")
    vm=transform_csv([pdir/"validation.csv"],f,d/"X_validation.npy",d/"y_validation.npy",prep,chunk)
    rx.unlink(); ry.unlink(); save_prep(d,prep,{"protocol":"P1_random","phase":"selection","fit":"frozen train","validation":"frozen validation","seed":SEED})
    return row("P1_random","selection",tm["rows"],vm["rows"],0,0,prep)


def selection_cross(protocol:str,pdir:Path,odir:Path,f:list[str],chunk:int)->dict:
    d=odir/"selection"; shutil.rmtree(d,ignore_errors=True); d.mkdir(parents=True)
    tx,ty,vx,vy=[d/n for n in ("_raw_train.npy","_raw_train_y.npy","_raw_val.npy","_raw_val_y.npy")]
    sm=raw_internal_split(pdir/"train.csv",f,tx,ty,vx,vy,chunk)
    prep=fit_transform_train(tx,d/"X_train.npy",f,chunk); copy_y(ty,d/"y_train.npy"); transform_raw(vx,d/"X_validation.npy",prep,chunk); copy_y(vy,d/"y_validation.npy")
    for p in (tx,ty,vx,vy): p.unlink()
    save_prep(d,prep,{"protocol":protocol,"phase":"selection","fit":"internal exact stratified 85% of frozen train","validation":"internal 15%","split_meta":sm})
    return row(protocol,"selection",sm["rows_train"],sm["rows_validation"],0,0,prep)


def final_phase(protocol:str,pdir:Path,odir:Path,f:list[str],chunk:int)->dict:
    d=odir/"final"; shutil.rmtree(d,ignore_errors=True); d.mkdir(parents=True)
    if protocol=="P1_random": fit=[pdir/"train.csv",pdir/"validation.csv"]; evals={"test":[pdir/"test.csv"]}
    else: fit=[pdir/"train.csv"]; evals={"ood":[pdir/"ood.csv"],"test":[pdir/"test.csv"]}
    rx,ry=d/"_raw_train.npy",d/"_raw_y.npy"; tm=raw_from_paths(fit,f,rx,ry,chunk)
    prep=fit_transform_train(rx,d/"X_train.npy",f,chunk); copy_y(ry,d/"y_train.npy"); em={}
    for name,paths in evals.items(): em[name]=transform_csv(paths,f,d/f"X_{name}.npy",d/f"y_{name}.npy",prep,chunk)
    rx.unlink(); ry.unlink(); save_prep(d,prep,{"protocol":protocol,"phase":"final","fit":"train+validation" if protocol=="P1_random" else "all frozen cross-day train","evaluation":em,"seed":SEED})
    return row(protocol,"final",tm["rows"],0,em.get("ood",{}).get("rows",0),em.get("test",{}).get("rows",0),prep)


def row(protocol,phase,fit,val,ood,test,prep):
    return {"protocol":protocol,"phase":phase,"fit_rows":fit,"validation_rows":val,"ood_rows":ood,"test_rows":test,"input_features":78,
            "dropped_constant":len(prep["dropped_constant"]),"dropped_all_missing":len(prep["dropped_all_missing"]),"output_features":len(prep["keep"]),
            "dropped_feature_names":"; ".join(prep["dropped_constant"]+prep["dropped_all_missing"])}


def artifacts(root:Path, summary:pd.DataFrame):
    tdir=root/"paper/latex/tables"; fdir=root/"paper/latex/figures"; cdir=root/"paper/figure_data"
    for d in (tdir,fdir,cdir): d.mkdir(parents=True,exist_ok=True)
    lines=[r"\begin{table*}[htbp]",r"\centering",r"\caption{Train-only preprocessing for CSE-CIC-IDS2018.}",r"\label{tab:csecic2018-preprocessing}",
           r"\begin{tabular}{llrrrrr}",r"\toprule",r"Protocol & Phase & Fit rows & Input & Const. drop & All-missing & Output \\",r"\midrule"]
    for _,r in summary.iterrows():
        p=str(r.protocol).replace("_",r"\_"); lines.append(f"{p} & {r.phase} & {int(r.fit_rows):,} & {int(r.input_features)} & {int(r.dropped_constant)} & {int(r.dropped_all_missing)} & {int(r.output_features)} \\\\")
    lines += [r"\bottomrule",r"\end{tabular}",r"\end{table*}",""]
    (tdir/"table_csecic2018_preprocessing.tex").write_text("\n".join(lines),encoding="utf-8")
    fd=summary[["protocol","phase","output_features"]].copy(); fd["plot_label"]=fd.protocol.str.extract(r"^(P\d)")[0]+"-"+fd.phase
    csv="fig_csecic2018_retained_features.csv"; fd[["plot_label","output_features"]].to_csv(cdir/csv,index=False)
    tex=rf'''\begin{{figure}}[htbp]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[ybar,width=0.95\linewidth,height=7cm,ylabel={{Retained features}},symbolic x coords={{P1-selection,P1-final,P2-selection,P2-final,P3-selection,P3-final}},xtick=data,x tick label style={{rotate=45,anchor=east}},ymin=0,ymax=78,grid=major]
\addplot table[x=plot_label,y=output_features,col sep=comma]{{paper/figure_data/{csv}}};
\end{{axis}}
\end{{tikzpicture}}
\caption{{Features retained after train-only preprocessing.}}
\label{{fig:csecic2018-retained-features}}
\end{{figure}}
'''
    (fdir/"fig_csecic2018_retained_features.tex").write_text(tex,encoding="utf-8")


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--chunk-size",type=int,default=CHUNK); args=ap.parse_args(); t0=time.perf_counter()
    root=root_dir(); ds=root/"datasets"/DATASET; splits=ds/"splits"; pre=ds/"preprocessed"; audit=ds/"audit"; pre.mkdir(parents=True,exist_ok=True)
    if "ALL_INVARIANTS_OK=True" not in (splits/"split_invariants.txt").read_text(): raise RuntimeError("Step 03 not closed")
    if "ALL_INVARIANTS_OK=True" not in (audit/"cleaning_invariants.txt").read_text(): raise RuntimeError("Step 02 not closed")
    features=pd.read_csv(audit/"schema_common_features.csv")["feature"].astype(str).tolist()
    if len(features)!=78: raise RuntimeError(f"expected 78 features, found {len(features)}")
    configs=[("P1_random",splits/"P1_random"),("P2_cross_day",splits/"P2_cross_day"),("P3_clean_cross_day",splits/"P3_clean_cross_day")]
    rows=[]
    for protocol,pdir in configs:
        print(f"[{protocol}] selection",flush=True); odir=pre/protocol; odir.mkdir(parents=True,exist_ok=True)
        rows.append(selection_p1(pdir,odir,features,args.chunk_size) if protocol=="P1_random" else selection_cross(protocol,pdir,odir,features,args.chunk_size))
        print(f"[{protocol}] final",flush=True); rows.append(final_phase(protocol,pdir,odir,features,args.chunk_size))
    s=pd.DataFrame(rows); s.to_csv(pre/"preprocessing_summary.csv",index=False); artifacts(root,s)
    txt=["OpenIDSBench - CSE-CIC-IDS2018 - Step 04 Train-only Preprocessing","="*78,"",
         "Stored X: median-imputed unscaled float32.","Scaler: train-only StandardScaler parameters saved separately.","+/-inf -> NaN before train-only median imputation.",""]
    for _,r in s.iterrows(): txt.append(f"{r.protocol}/{r.phase}: fit_rows={int(r.fit_rows):,}, output_features={int(r.output_features)}, dropped=[{r.dropped_feature_names}]")
    txt += ["",f"Wall time seconds: {time.perf_counter()-t0:.3f}","STEP04_OK=True"]
    (pre/"preprocessing_summary.txt").write_text("\n".join(txt)+"\n",encoding="utf-8")
    print("\nPreprocessing completed successfully."); print(s.to_string(index=False)); print("STEP04_OK=True")

if __name__ == "__main__":
    main()
