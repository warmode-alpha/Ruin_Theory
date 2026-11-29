"""Phase 1 tests: config, reproducible RNG, buy-and-hold wealth."""
import dataclasses

import numpy as np
import pytest
import yaml

from ruin.config import load_config, DEFAULT_CONFIG
from ruin.investor import wealth_paths
from ruin.rng import get_rng


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_config_values(cfg):
    assert cfg.ruin.barrier_losses == (0.5, 0.7, 0.9)
    assert cfg.ruin.barrier_levels == (0.5, 0.3, 0.1)
    assert cfg.ruin.horizons_years == (1, 3, 5, 10)
    assert cfg.ruin.horizon_days(10) == 2520
    assert cfg.portfolios.sizes == (1, 3, 5, 10)


def test_config_frozen(cfg):
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.seed = 1


def _write_cfg(tmp_path, mutate):
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text())
    mutate(raw)
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw))
    return p


def test_invalid_barrier_rejected(tmp_path):
    p = _write_cfg(tmp_path, lambda r: r["ruin"].__setitem__("barrier_losses", [1.2]))
    with pytest.raises(ValueError):
        load_config(p)


def test_unimplemented_extensions_rejected(tmp_path):
    p = _write_cfg(tmp_path, lambda r: r["investor"].__setitem__("leverage", 2.0))
    with pytest.raises(NotImplementedError):
        load_config(p)


def test_rng_reproducible_and_independent():
    a1 = get_rng(42, "mc_gbm").standard_normal(5)
    a2 = get_rng(42, "mc_gbm").standard_normal(5)
    b = get_rng(42, "mc_garch").standard_normal(5)
    c = get_rng(43, "mc_gbm").standard_normal(5)
    np.testing.assert_array_equal(a1, a2)
    assert not np.allclose(a1, b)
    assert not np.allclose(a1, c)


def test_wealth_buy_and_hold(cfg):
    # two assets: one doubles, one halves -> equal-weight buy-and-hold = 0.5*2 + 0.5*0.5
    rel = np.array([[1.0, 1.0], [2.0, 0.5]])
    w = wealth_paths(rel, cfg.investor)
    np.testing.assert_allclose(w, [1.0, 1.25])


def test_wealth_batched_shape(cfg):
    rel = np.ones((7, 11, 3))  # 7 paths, 10 steps, 3 assets
    assert wealth_paths(rel, cfg.investor).shape == (7, 11)
