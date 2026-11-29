"""Command-line entry point: ``python -m ruin <command>``.

Commands
  check   validate config, print the design grid, write a run snapshot (Phase 1 smoke test)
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
    print(f"MC sims: {cfg.models['n_sims']}  models: {cfg.models['enabled']}")
    print(f"data source: {cfg.data.source}  universe: {cfg.data.universe}")
    n_cells = len(r.barrier_losses) * len(r.horizons_years) * len(cfg.portfolios.sizes)
    print(f"design grid: {n_cells} cells (barrier x horizon x size)")
    out = snapshot_run(cfg, "check")
    print(f"snapshot: {out}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="ruin")
    ap.add_argument("--config", default=None, help="path to config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").set_defaults(func=cmd_check)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
