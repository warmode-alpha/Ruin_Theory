"""Command-line entry point: ``python -m ruin <command>``.

Commands
  check     validate config, print the design grid, write a run snapshot
  download  fetch NSE reference files + Yahoo prices into data/raw
  clean     clean prices, apply exclusion rules, survivorship audit -> data/processed
"""
from __future__ import annotations

import argparse

from .config import load_config
from .run_log import snapshot_run


def cmd_check(args) -> None:
    cfg = load_config(args.config)
    r = cfg.ruin
    print(f"config : {cfg.source_path}")
    print(f"seed   : {cfg.seed}")
    print("barriers (loss -> wealth level):",
          ", ".join(f"{l:.0%}->{w:.2f}W0" for l, w in zip(r.barrier_losses, r.barrier_levels)))
    print("horizons (years -> daily steps):",
          ", ".join(f"{h}y->{r.horizon_days(h)}d" for h in r.horizons_years))
    print(f"portfolio sizes: {cfg.portfolios.sizes}  draws/start-date: {cfg.portfolios.n_draws}")
    print(f"MC sims: stock {cfg.models['n_sims_stock']}, portfolio {cfg.models['n_sims_portfolio']}  models: {cfg.models['enabled']}")
    print(f"data source: {cfg.data.source}  universe: {cfg.data.universe}")
    n_cells = len(r.barrier_losses) * len(r.horizons_years) * len(cfg.portfolios.sizes)
    print(f"design grid: {n_cells} cells (barrier x horizon x size)")
    out = snapshot_run(cfg, "check")
    print(f"snapshot: {out}")


def cmd_download(args) -> None:
    from .data.pipeline import download
    download(load_config(args.config))


def cmd_clean(args) -> None:
    from .data.pipeline import clean_and_audit
    out = clean_and_audit(load_config(args.config), run_audit=not args.skip_audit)
    for k, v in out["summary"].items():
        print(f"{k:32s} {v}")
    print(out["status"].to_string())
    print(out["reasons"].to_string())
    print(out["elig_year"].to_string())


def cmd_snapshot(args) -> None:
    from .data.pipeline import save_snapshot
    save_snapshot(load_config(args.config), args.stamp)


def cmd_empirical(args) -> None:
    from .empirical_pipeline import main as run_emp
    summ = run_emp(load_config(args.config))
    import pandas as pd
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(summ.to_string(index=False))


def cmd_models(args) -> None:
    from .model_pipeline import main as run_models, ALL_MODELS
    import pandas as pd
    agg = run_models(load_config(args.config))
    grid = agg.pivot_table(index=["barrier_loss", "T", "n"], columns="model", values="p_model")[ALL_MODELS]
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print((grid * 100).round(2).to_string())


def cmd_compare(args) -> None:
    from .compare_pipeline import main as run_cmp
    import pandas as pd
    out = run_cmp(load_config(args.config))
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        for k in ["ratio_grid", "ratio_grid_ex", "spearman", "vr", "size"]:
            print(f"\n== {k} ==")
            print(out[k].round(3).to_string())
        print(out["corr"])


def cmd_paper(args) -> None:
    from .plots import make_all as figs
    from .tables import make_all as tabs
    cfg = load_config(args.config)
    for f in tabs(cfg):
        print("table", f)
    for f in figs(cfg):
        print("figure", f)


def main() -> None:
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ap = argparse.ArgumentParser(prog="ruin")
    ap.add_argument("--config", default=None, help="path to config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").set_defaults(func=cmd_check)
    sub.add_parser("download", help="Phase 2: fetch universe + prices").set_defaults(func=cmd_download)
    pc = sub.add_parser("clean", help="Phase 2: clean, corrections, eligibility, survivorship audit")
    pc.add_argument("--skip-audit", action="store_true", help="skip the (slow) delisted-ticker probe")
    pc.set_defaults(func=cmd_clean)
    sub.add_parser("empirical", help="Phase 3: empirical first-passage P(ruin)").set_defaults(
        func=cmd_empirical)
    sub.add_parser("models", help="Phase 4: model-based P(ruin)").set_defaults(func=cmd_models)
    sub.add_parser("compare", help="Phase 5: comparisons, rankings, diagnostics").set_defaults(func=cmd_compare)
    sub.add_parser("paper", help="Phase 6: figures (PNG+PDF) and tables (CSV+LaTeX)").set_defaults(func=cmd_paper)
    ps = sub.add_parser("snapshot", help="save dated compressed copy of raw download")
    ps.add_argument("--stamp", default=None, help="YYYYMMDD label (default today)")
    ps.set_defaults(func=cmd_snapshot)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
