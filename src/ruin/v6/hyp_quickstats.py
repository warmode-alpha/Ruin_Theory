"""Quick statistics behind the floor hypotheses doc (Dec 2026): persistence, drawdown depth/length, delayed beta,
zero-return and band-move shares, loser persistence, per market. Writes outputs/tables/v6/hyp_quickstats.csv.
Usage: python -m ruin.v6.hyp_quickstats"""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from ruin.v6 import xmarket as X
MK=["india","brazil","korea","taiwan","indonesia","south_africa","us"]
rows=[]
for m in MK:
    X.load(m); P,cal,I=X.G["P"],X.G["cal"],X.G["I"]
    l,_=X._ew_series()
    lv=l.to_numpy()
    def vr(k):
        y=np.add.reduceat(lv,np.arange(0,len(lv),k))[:-1]; return y.var()/(k*lv.var())
    # monthly return autocorr
    mret=pd.Series(lv,index=l.index).resample("ME").sum()
    ac1=mret.autocorr(1); ac3=mret.rolling(3).sum().autocorr(3)
    # drawdowns of EW market
    w=np.exp(np.cumsum(lv)); dd=w/np.maximum.accumulate(w)
    maxdd=1-dd.min()
    # time spent >30% below peak, and longest spell below -30%
    under=dd<0.7; frac30=under.mean()
    sp=0;best=0
    for u in under:
        sp=sp+1 if u else 0; best=max(best,sp)
    # lead-lag: regress EW return on index return lags 0..5 (daily, on index calendar)
    ir=np.diff(np.log(I)); ir=pd.Series(ir,index=cal[1:]).reindex(l.index).fillna(0).to_numpy()
    Xm=np.column_stack([np.ones(len(ir)-5)]+[ir[5-k:len(ir)-k] for k in range(6)])
    b=np.linalg.lstsq(Xm,lv[5:],rcond=None)[0]
    lagshare=b[2:].sum()/b[1:].sum()
    # stale prices: share of eligible stock-days with zero return
    zs=[];lim=[];cont=[]
    starts=sorted(X.G["elig"])
    rng=np.random.default_rng(0)
    for s in starts[::6]:
        i0=cal.get_loc(s); js=X.G["elig"][s]
        seg=P[i0:i0+126,js]
        r=np.diff(np.log(seg),axis=0); r=r[np.isfinite(r)]
        zs.append((r==0).mean())
        a=np.abs(np.expm1(r)); lim.append(((a>0.048)&(a<=0.0505)|(a>0.097)&(a<=0.1005)|(a>0.197)&(a<=0.2005)).mean())
    # loser persistence: stocks down >=30% over prior 6m, P(further -20% next 6m) vs others
    lp=[];op=[]
    for s in starts[6::3]:
        i0=cal.get_loc(s)
        if i0+126>=len(cal): break
        js=X.G["elig"][s]
        past=P[i0,js]/P[i0-126,js]-1; fut=P[i0+126,js]/P[i0,js]-1
        ok=np.isfinite(past)&np.isfinite(fut)
        lo=ok&(past<=-0.3); ot=ok&(past>-0.3)
        if lo.sum()>=5: lp.append((fut[lo]<=-0.2).mean()); op.append((fut[ot]<=-0.2).mean())
    rows.append(dict(market=m,vr1m=vr(21),vr3m=vr(63),vr1y=vr(252),ac1_month=ac1,ac_quarter=ac3,ew_maxdd=maxdd,
        frac_below30=frac30,longest_below30_days=best,lag_share_beta=lagshare,zero_ret_share=np.mean(zs),
        limit_move_share=np.mean(lim),loser_P_fall20=np.mean(lp),other_P_fall20=np.mean(op)))
d=pd.DataFrame(rows).set_index("market")
pd.set_option("display.width",250); print(d.T.round(3))
d.to_csv("outputs/tables/v6/hyp_quickstats.csv")
