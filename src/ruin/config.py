"""Typed configuration loader.

All parameters live in ``config/config.yaml``. This module turns the YAML into
frozen dataclasses so that (a) typos fail loudly, (b) values cannot be mutated
mid-run, and (c) every module reads settings from one place.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, fields
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"


@dataclass(frozen=True)
class RuinCfg:
    barrier_losses: tuple[float, ...]
    horizons_years: tuple[int, ...]
    trading_days_per_year: int
    barrier_check: str

    @property
    def barrier_levels(self) -> tuple[float, ...]:
        """Wealth levels (as a fraction of W0) at which ruin occurs: 1 - loss."""
        return tuple(round(1.0 - loss, 10) for loss in self.barrier_losses)

    def horizon_days(self, years: float) -> int:
        return int(round(years * self.trading_days_per_year))


@dataclass(frozen=True)
class InvestorCfg:
    initial_wealth: float
    strategy: str
    withdrawal_rate_annual: float
    leverage: float


@dataclass(frozen=True)
class PortfolioCfg:
    sizes: tuple[int, ...]
    weighting: str
    n_draws: int
    draw_with_replacement: bool


@dataclass(frozen=True)
class EmpiricalCfg:
    rolling_start_frequency: str
    require_full_horizon: bool


@dataclass(frozen=True)
class CleaningCfg:
    min_history_years: float
    max_ffill_days: int
    stale_min_days: int
    spike_threshold: float
    review_move_threshold: float
    calendar_min_coverage: float
    gap_jump_truncate: bool = True   # False for Prowess (see clean.py step 2d)


@dataclass(frozen=True)
class EligibilityCfg:
    lookback_days: int
    min_volume_days: int
    max_zero_volume_share: float
    min_median_traded_value_inr: float
    traded_value_base_year: int
    cpi_source: str
    no_row_means_no_trade: bool = False  # Prowess stores no row on no-trade days


@dataclass(frozen=True)
class DataCfg:
    source: str
    universe: str
    universe_url: str
    ticker_suffix: str
    benchmark_ticker: str
    start_date: str
    sample_start: str
    end_date: str | None
    price_field: str
    raw_dir: Path
    processed_dir: Path
    reference_dir: Path
    snapshot_dir: Path
    corporate_actions_file: Path
    long_gap_policy: str
    cleaning: CleaningCfg
    eligibility: EligibilityCfg
    prowess: dict | None = None      # Prowess file locations and exchange choice
    delisting: dict | None = None    # delisting-return assumptions (survivorship-free data)


@dataclass(frozen=True)
class Config:
    seed: int
    ruin: RuinCfg
    investor: InvestorCfg
    portfolios: PortfolioCfg
    empirical: EmpiricalCfg
    data: DataCfg
    models: dict[str, Any]
    risk_measures: dict[str, Any]
    outputs: dict[str, Any]
    source_path: Path

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["source_path"] = str(self.source_path)
        return d


def _validate(cfg: Config) -> None:
    r = cfg.ruin
    if not all(0.0 < x < 1.0 for x in r.barrier_losses):
        raise ValueError(f"barrier_losses must be in (0,1): {r.barrier_losses}")
    if not all(h > 0 for h in r.horizons_years):
        raise ValueError("horizons_years must be positive")
    if r.barrier_check != "close":
        raise ValueError("only barrier_check='close' is implemented")
    if not all(s >= 1 for s in cfg.portfolios.sizes):
        raise ValueError("portfolio sizes must be >= 1")
    inv = cfg.investor
    if inv.strategy != "buy_and_hold":
        raise NotImplementedError("only buy_and_hold is implemented")
    if inv.withdrawal_rate_annual != 0.0 or inv.leverage != 1.0:
        raise NotImplementedError(
            "withdrawals/leverage are reserved for a later extension; set to 0.0 / 1.0"
        )


def _typed(cls, values: dict):
    """Build a dataclass, casting each value to its annotated type.

    (PyYAML reads e.g. ``1.0e7`` as a string, so we never trust YAML typing.)
    """
    casts = {"int": int, "float": float, "str": str, "bool": bool}
    return cls(**{f.name: casts[f.type](values[f.name]) for f in fields(cls) if f.name in values})


def load_config(path: str | Path | None = None) -> Config:
    """Load and validate the YAML config. Relative paths resolve to the project root."""
    path = Path(path) if path else DEFAULT_CONFIG
    raw = yaml.safe_load(path.read_text())

    d = raw["data"]
    paths = {"raw_dir", "processed_dir", "reference_dir", "snapshot_dir", "corporate_actions_file"}
    data = DataCfg(
        **{k: v for k, v in d.items() if k not in paths | {"cleaning", "eligibility"}},
        **{k: PROJECT_ROOT / d[k] for k in paths},
        cleaning=_typed(CleaningCfg, d["cleaning"]),
        eligibility=_typed(EligibilityCfg, d["eligibility"]),
    )
    r = raw["ruin"]
    p = raw["portfolios"]
    cfg = Config(
        seed=int(raw["seed"]),
        ruin=RuinCfg(
            barrier_losses=tuple(float(x) for x in r["barrier_losses"]),
            horizons_years=tuple(int(x) for x in r["horizons_years"]),
            trading_days_per_year=int(r["trading_days_per_year"]),
            barrier_check=r["barrier_check"],
        ),
        investor=InvestorCfg(**raw["investor"]),
        portfolios=PortfolioCfg(
            sizes=tuple(int(x) for x in p["sizes"]),
            weighting=p["weighting"],
            n_draws=int(p["n_draws"]),
            draw_with_replacement=bool(p["draw_with_replacement"]),
        ),
        empirical=EmpiricalCfg(**raw["empirical"]),
        data=data,
        models=raw["models"],
        risk_measures=raw["risk_measures"],
        outputs=raw["outputs"],
        source_path=path.resolve(),
    )
    _validate(cfg)
    return cfg
