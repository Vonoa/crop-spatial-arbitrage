"""Correct version: recompute climatology on the UNFILTERED panel (cells <=14),
exactly as the notebook does, then compare pre-cutoff z-scores."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
nb=json.load(open("partc.ipynb"))
cc=[(i,"".join(c["source"])) for i,c in enumerate(nb["cells"]) if c["cell_type"]=="code"]
ns={"__name__":"__main__","display":print}
for i,src in cc:
    if i<=14: exec(compile(src,f"<c{i}>","exec"),ns)   # stops BEFORE the climatology cell

X, index, MPD = ns["X"], ns["index"], ns["MONTH_PER_DAY"]
TI, PI = ns["TEMP_MAX_IDX"], ns["PRECIP_IDX"]
cem, amz = ns["compute_expanding_monthly_climatology"], ns["apply_monthly_zscore"]
print("unfiltered panel:", X.shape)

mu,sd,mo = cem(X, index, var_indices=(TI,PI))
ZT0, ZR0 = amz(X,mu,sd,mo,TI), amz(X,mu,sd,mo,PI)

rng=np.random.default_rng(1)
for lm in [7,6,5,4,3]:
    post = MPD>lm; pre=~post
    Xp=X.copy(); Xp[:,post,:]=rng.normal(40,30,size=Xp[:,post,:].shape)
    mup,sdp,mop = cem(Xp, index, var_indices=(TI,PI))
    ZTp, ZRp = amz(Xp,mup,sdp,mop,TI), amz(Xp,mup,sdp,mop,PI)
    dT=np.nanmax(np.abs(ZT0[:,pre]-ZTp[:,pre])); dR=np.nanmax(np.abs(ZR0[:,pre]-ZRp[:,pre]))
    ok = np.allclose(ZT0[:,pre],ZTp[:,pre],equal_nan=True) and np.allclose(ZR0[:,pre],ZRp[:,pre],equal_nan=True)
    print(f"  last_month={lm}: max|dZ_T|={dT:.2e}  max|dZ_R|={dR:.2e}  {'PASS' if ok else 'FAIL'}")
