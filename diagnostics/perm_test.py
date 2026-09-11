"""Permutation test with a proper null distribution.

Fixed hyperparameters (no inner tuning) so many draws are affordable; the real
arm is scored with the SAME fixed config, so real and null are directly comparable.
Usage: perm_test.py <last_month> <seed_start> <n_seeds>   (seed -1 = the real data)
"""
import json, sys, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg")
import xgboost as xgb

nb=json.load(open("notebooks/PartC_InSeason_Cutoff_Study_FR_DE.ipynb"))
cc=[(i,"".join(c["source"])) for i,c in enumerate(nb["cells"]) if c["cell_type"]=="code"]
ns={"__name__":"__main__","display":print}
for i,src in cc:
    if i<=16: exec(compile(src,f"<c{i}>","exec"),ns)

X,Z_T,Z_R,y_rel,index = ns["X"],ns["Z_T"],ns["Z_R"],ns["y_rel"],ns["index"]
MPD=ns["MONTH_PER_DAY"]; years=np.array([y for _,y in index])
CFG=ns["XGB_GRID"][1]
cands=[y for y in sorted(set(years.tolist())) if ns["TRAIN_TEST_FLOOR_YEAR"]<=y<=ns["TEST_END_YEAR"]]

def run(last_month, seed):
    ZT,ZR,XX = Z_T,Z_R,X
    if seed>=0:
        rng=np.random.default_rng(seed)
        ZT,ZR,XX = Z_T.copy(),Z_R.copy(),X.copy()
        for yv in np.unique(years):
            idx=np.where(years==yv)[0]; perm=rng.permutation(idx)
            ZT[idx],ZR[idx],XX[idx]=Z_T[perm],Z_R[perm],X[perm]
    dm=MPD<=last_month
    ZTa,ZRa=ZT[:,dm],ZR[:,dm]
    feat=ns["build_residual_features_cut"](XX,ZT,ZR,last_month)
    ps=np.full(len(index),np.nan); ph=np.full(len(index),np.nan)
    for ty in cands:
        tr,te=ns["walk_forward_year_masks"](index,ty)
        if tr is None: continue
        Ytr=y_rel[tr]
        p=ns["fit_structural_stage"](Ytr,ZTa[tr],ZRa[tr])
        yh_tr,_,_=ns["structural_predict"](p,ZTa[tr],ZRa[tr])
        yh_te,_,_=ns["structural_predict"](p,ZTa[te],ZRa[te])
        m=xgb.XGBRegressor(**CFG,subsample=0.8,colsample_bytree=0.8,random_state=1,
                           min_child_weight=3,gamma=0.1)
        m.fit(feat[tr].reset_index(drop=True),Ytr-yh_tr)
        ps[te]=yh_te; ph[te]=yh_te+m.predict(feat[te].reset_index(drop=True))
    out={}
    for nm,pr in [("structural",ps),("hybrid",ph)]:
        msk=~np.isnan(pr); ics=[]
        for ty in sorted(set(years[msk])):
            s=msk&(years==ty)
            if s.sum()<3: continue
            r=spearmanr(pr[s],y_rel[s])[0]
            if not np.isnan(r): ics.append(r)
        out[nm]=float(np.mean(ics))
    return out

lm=int(sys.argv[1]); s0=int(sys.argv[2]); n=int(sys.argv[3])
rows=[]
for sd in range(s0,s0+n):
    r=run(lm,sd)
    rows.append(dict(last_month=lm,seed=sd,**r))
    print(f"  lm={lm} seed={sd:>3}  structural={r['structural']:+.4f}  hybrid={r['hybrid']:+.4f}",flush=True)
    pd.DataFrame([rows[-1]]).to_csv("perm_results.csv",mode="a",header=False,index=False)
f="perm_results_unused.csv"
pd.DataFrame(rows).to_csv(f,mode="a",header=not os.path.exists(f),index=False)
