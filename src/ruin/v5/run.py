"""v5 driver: hedging backtest. Usage: python -m ruin.v5.run [run|tables]

run     backtest every lever and combination on all monthly start dates (about 10 min on 4 cores);
        writes data/processed/v5_hedge_per_start.parquet and v5_stop_diag.pkl
tables  aggregates to outputs/tables/v5/*.csv and a section of paper/experimental_log_v5.md
"""
from __future__ import annotations

import logging
import pickle
import sys

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_config
from ..empirical import newey_west_se
from ..run_log import ExperimentLog, snapshot_run
from . import hedges as Hm

log = logging.getLogger(__name__)

LABELS = {
    "base": "Unhedged buy-and-hold",
    "stop_tr30": "30% trailing stop per stock (next open, circuits)",
    "stop_tr30_close": "30% trailing stop, filled at trigger close (ideal)",
    "stop_tr20": "20% trailing stop per stock",
    "stop_fx30": "Stop 30% below cost per stock",
    "brake20": "Portfolio brake: halve at -20% from peak",
    "nifty_put": "Quarterly 10% OTM Nifty puts, 100% notional",
    "nifty_put_x1.5": "Nifty puts, premiums x1.5",
    "nifty_collar": "Nifty collar (10% OTM put, 10% OTM call)",
    "ss_put": "15% OTM puts on F&O stocks (rank <= 200)",
    "del_exit": "Exit on Nifty 500 deletion announcement",
    "surv_screen": "Skip stocks under surveillance (now or past 12m)",
    "surv_exit": "Surveillance screen + exit on entry",
    "screens": "Surveillance screen/exit + deletion exit",
    "voltgt20": "Volatility target 20% (monthly, rest T-bills)",
    "qkelly": "Quarter Kelly (6% premium, trailing vol)",
    "bucket20": "20% ring-fenced T-bill bucket",
    "bucket30": "30% ring-fenced T-bill bucket",
    "C1_screens+stop": "Screens + 30% trailing stop",
    "C2_screens+stop+bucket20": "Screens + stop + 20% bucket",
    "C3_screens+brake+collar": "Screens + brake + Nifty collar",
    "C4_screens+voltgt20": "Screens + vol target",
    "C5_screens+stop+collar+bucket20": "Screens + stop + collar + 20% bucket",
    "C6_screens+ss_put+nifty_put": "Screens + single-stock puts + Nifty puts",
    "C7_stop+bucket20": "30% trailing stop + 20% bucket",
    "C8_brake+nifty_put": "Brake + Nifty puts",
    "index_nifty50": "Reference: Nifty 50 TRI bought at start",
}


class V5Log(ExperimentLog):
    def __init__(self, cfg):
        cfg.outputs["experimental_log"] = "paper/experimental_log_v5.md"
        super().__init__(cfg)


def step_run():
    cfg = load_config()
    snapshot_run(cfg, "v5_hedges")
    ps, drows = Hm.run_all(cfg)
    proc = cfg.data.processed_dir
    ps.to_parquet(proc / "v5_hedge_per_start.parquet", index=False)
    with open(proc / "v5_stop_diag.pkl", "wb") as f:
        pickle.dump(drows, f)
    print(ps.shape)


def aggregate(ps: pd.DataFrame, sample: str) -> pd.DataFrame:
    if sample == "post2014":
        ps = ps[ps["start_date"] >= Hm.SURV_START]
    else:
        ps = ps[~ps["strategy"].isin([k for k, v in Hm.STRATEGIES.items() if v[1] == "scr"])]
    out = []
    for (T, n), g in ps.groupby(["T", "n"]):
        base = g[g["strategy"] == "base"].set_index("start_date")
        for strat, h in g.groupby("strategy"):
            h = h.set_index("start_date")
            if strat == "index_nifty50":
                pass
            b = base.loc[h.index]
            r = {"sample": sample, "T": T, "n": n, "strategy": strat, "n_starts": len(h)}
            for c in ("p50", "p70", "p90", "mean", "median", "ce2", "p_loss"):
                r[c] = h[c].mean()
            r["g"] = np.exp(h["mlog"].mean() / T) - 1                     # expected geometric CAGR
            r["cagr_median"] = np.exp(np.log(h["median"]).mean() / T) - 1
            for c in ("p50", "p70", "p90"):
                d = (h[c] - b[c]).to_numpy()
                r[f"d_{c}"] = d.mean()
                r[f"d_{c}_se"] = newey_west_se(d, 12 * T)
                r[f"cut_{c}"] = 1 - h[c].mean() / b[c].mean() if b[c].mean() > 0 else np.nan
            d = (h["mlog"] - b["mlog"]).to_numpy() / T
            r["d_g"] = d.mean()
            r["d_g_se"] = newey_west_se(d, 12 * T)
            d = (h["ce2"] - b["ce2"]).to_numpy()
            r["d_ce2"] = d.mean()
            out.append(r)
    res = pd.DataFrame(out)
    res["label"] = res["strategy"].map(LABELS)
    return res


def stop_diag(cfg, drows) -> tuple[pd.DataFrame, pd.DataFrame]:
    chars = pd.read_parquet(cfg.data.processed_dir / "v4_chars.parquet")[["start_date", "ticker", "bucket"]]
    rec = []
    for r in drows:
        for t, fr, dl in zip(r["tickers"], r["fill_ratios"], r["delays"]):
            rec.append((r["start_date"], t, fr, dl))
    f = pd.DataFrame(rec, columns=["start_date", "ticker", "fill_vs_stop", "delay"])
    f = f.merge(chars, on=["start_date", "ticker"], how="left")
    f["bucket"] = f["bucket"].replace({"nan": "Unranked"}).fillna("Unranked")

    def summ(x):
        return pd.Series({"stops_filled": len(x), "median_fill_vs_stop": x["fill_vs_stop"].median(),
                          "p05_fill_vs_stop": x["fill_vs_stop"].quantile(0.05),
                          "p01_fill_vs_stop": x["fill_vs_stop"].quantile(0.01),
                          "share_gap_gt5pct": (x["fill_vs_stop"] < 0.95).mean(),
                          "share_gap_gt10pct": (x["fill_vs_stop"] < 0.90).mean(),
                          "share_gap_gt20pct": (x["fill_vs_stop"] < 0.80).mean(),
                          "share_delayed_by_circuit": (x["delay"] > 1).mean(),
                          "mean_delay_if_delayed": x.loc[x["delay"] > 1, "delay"].mean()})
    gap = f.groupby("bucket").apply(summ)
    gap.loc["All"] = summ(f)
    d = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, list)} for r in drows])
    return gap, d


def step_tables():
    cfg = load_config()
    proc = cfg.data.processed_dir
    tdir = PROJECT_ROOT / cfg.outputs["tables_dir"] / "v5"
    tdir.mkdir(parents=True, exist_ok=True)
    ps = pd.read_parquet(proc / "v5_hedge_per_start.parquet")
    with open(proc / "v5_stop_diag.pkl", "rb") as f:
        drows = pickle.load(f)
    res = pd.concat([aggregate(ps, "full"), aggregate(ps, "post2014")], ignore_index=True)
    res.to_csv(tdir / "hedge_results.csv", index=False)
    gap, d = stop_diag(cfg, drows)
    gap.to_csv(tdir / "stop_gap_diagnostics.csv")
    d.to_csv(tdir / "hedge_per_start_diagnostics.csv", index=False)
    costs = pd.Series({
        "nifty_put_premium_pa_mean": d["put_prem_pa"].mean(),
        "nifty_call_premium_pa_mean": d["call_prem_pa"].mean(),
        "ss_put_premium_pa_mean": d["sput_prem_pa"].mean(),
        "ss_put_coverage_share": d["sput_cover"].mean(),
        "stop_tr30_trigger_rate_1y": d["trig_rate"].mean(),
        "stop_unsold_within_1y": d["unsold_rate"].mean(),
        "del_exit_rate_1y": d["del_rate"].mean(),
        "surv_entry_rate_1y": d["surv_rate"].mean(),
        "screen_excluded_share": d["screen_excluded"].mean(),
    })
    costs.to_csv(tdir / "hedge_cost_inputs.csv", header=["value"])
    cols = ["strategy", "p50", "d_p50", "d_p50_se", "cut_p50", "p70", "cut_p70", "p90", "g", "d_g", "d_g_se",
            "median", "ce2", "p_loss"]
    L = V5Log(cfg)
    for sample in ("full", "post2014"):
        for T, n in ((1, 1), (3, 1), (5, 1), (10, 1), (1, 5), (5, 5), (1, 10), (5, 10), (10, 10)):
            t = res[(res["sample"] == sample) & (res["T"] == T) & (res["n"] == n)]
            if t.empty:
                continue
            L.section(f"v5 hedges ({sample} sample): T={T}y, n={n}",
                      text=("p_b = P(total wealth touches 1-b within T). d_ = strategy minus unhedged on the same start "
                            "dates (Newey-West SE, lag 12T); cut_ = relative reduction. g = expected geometric CAGR "
                            "exp(E log W_T / T) - 1; d_g its difference vs unhedged (cost drag if negative)."),
                      table=t[cols].set_index("strategy"), floatfmt=".4f")
    L.section("v5 stop-loss execution: fill price relative to the stop level (single stocks, 1-year windows)",
              text="Fill = next open on which the stock trades and is not locked at the lower circuit.",
              table=gap, floatfmt=".3f")
    L.section("v5 hedge cost inputs and signal frequencies (averages over start dates)", table=costs.to_frame("value"),
              floatfmt=".4f")
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(res[res["T"].isin([1, 5]) & res["n"].isin([1, 10])][["sample", "T", "n"] + cols].round(3).to_string(index=False))
        print(gap.round(3)); print(costs.round(4))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for step in sys.argv[1:] or ["run", "tables"]:
        {"run": step_run, "tables": step_tables}[step]()
