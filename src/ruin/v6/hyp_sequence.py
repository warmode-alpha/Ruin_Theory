"""Block-reshuffle, run-up and spell-overlap tests behind the floor hypotheses doc (v2). Writes outputs/tables/v6/hyp_sequence_tests.csv.
Usage: python -m ruin.v6.hyp_sequence"""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from ruin.v6 import xmarket as X
MK=["india","brazil","korea","taiwan","indonesia","south_africa","us"]
rng=np.random.default_rng(1)
def block_shuffle(l,L):
    n=len(l)//L; b=l[:n*L].reshape(n,L); return b[rng.permutation(n)].ravel()
ser={}; rows=[]
for m in MK:
    X.load(m); l,_=X._ew_series(); ser[m]=l; lv=l.to_numpy()
    r={"market":m,"actual":X._halve5(lv)}
    for L in (1,5,21,63,252,504):
        r[f"L{L}"]=np.mean([X._halve5(block_shuffle(lv,L)) for _ in range(30)])
    # boom-bust: trailing 2y EW log return at start vs 30-stock 5y halving
    a=pd.read_parquet(X.PROC/f"{m}_per_start.parquet"); a=a[a["T"]==5].set_index("start")
    c=l.cumsum()
    tr=[c.asof(s)-c.asof(s-pd.DateOffset(years=2)) if s-pd.DateOffset(years=2)>=c.index[0] else np.nan for s in a.index]
    a["runup2y"]=tr
    a=a.dropna(subset=["runup2y","p50_n30"])
    hi=a["runup2y"]>=a["runup2y"].quantile(0.75)
    r["corr_runup_floor"]=a[["runup2y","p50_n30"]].corr().iloc[0,1]
    r["floor_after_top_quartile_runup"]=a.loc[hi,"p50_n30"].mean(); r["floor_other"]=a.loc[~hi,"p50_n30"].mean()
    rows.append(r)
d=pd.DataFrame(rows).set_index("market"); print(d.round(3).T.to_string())
# global vs local: other markets' EW drawdown inside India's spells; monthly corr with India
m_ret=pd.DataFrame({k:v.resample("ME").sum() for k,v in ser.items()})
print(m_ret.corr().loc["india"].round(2).to_string())
for a_,b_ in (("2008-03-04","2009-12-24"),("2011-08-01","2014-05-16"),("2018-09-24","2020-11-27")):
    seg=m_ret.loc[a_:b_]; w=np.exp(seg.cumsum()); dd=1-(w/w.cummax()).min()
    print(a_,b_,"maxdd within spell:",dd.round(2).to_dict())
d.to_csv("outputs/tables/v6/hyp_sequence_tests.csv")
