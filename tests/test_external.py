"""Tests for the browser-collected dataset loaders (ruin.data.external) and the v4 forecast helpers."""
import numpy as np
import pandas as pd

from ruin.data import external as X
from ruin.v4 import forecast as F
from ruin.models.gbm import first_passage_prob


def _write(tmp, name, header, rows):
    (tmp / name).write_text(header + "\n" + "\n".join(rows) + "\n")


def test_tbill_load_validate_and_splice(tmp_path):
    h = ",".join(X.SCHEMAS["tbill"]["cols"])
    _write(tmp_path, "india_tbill_91d.csv", h, [
        "2006-01-04,6.50,,500,DBIE,http://x,",
        "2006-01-11,,98.40,500,DBIE,http://x,",          # yield from price
        "2006-01-11,,98.40,500,DBIE,http://x,",          # exact duplicate
        "04/01/2006,6.4,,500,RBI,,"])                    # bad date, bad enum, no url
    d, iss = X.load("tbill", tmp_path)
    assert len(d) == 2
    assert any("non-ISO" in i for i in iss) and any("source" in i for i in iss) and any("duplicate" in i for i in iss)
    y = X.tbill_yield(d)
    assert abs(y.iloc[1] - (1.6 / 98.4 * 365 / 91 * 100)) < 1e-9
    fred = tmp_path / "fred.csv"
    fred.write_text("date,rate_pct\n2011-11-01,8.8\n2011-12-01,8.5\n")
    m = X.monthly_cash_rate(fred, d)
    assert m.index.min() == pd.Timestamp("2006-01-01") and m.loc["2011-11-01"] == 8.8


def test_header_mismatch_reported(tmp_path):
    _write(tmp_path, "promoter_pledge_2015.csv", "symbol,quarter_end", ["ABC,2015-03-31"])
    d, iss = X.load("pledge", tmp_path)
    assert d.empty and any("header" in i for i in iss)


def test_index_members_rebuilt_backwards():
    ch = pd.DataFrame({"index_name": ["NIFTY 50"] * 2, "effective_date": pd.to_datetime(["2020-03-27", "2020-09-25"]),
                       "action": ["ADD", "REMOVE"], "id": ["NEW", "OLD"]})
    mem = X.index_members_at(ch, {"A", "NEW"}, "2026-11-30", "NIFTY 50", ["2020-01-01", "2020-06-01", "2021-01-01"])
    assert mem[pd.Timestamp("2021-01-01")] == {"A", "NEW"}
    assert mem[pd.Timestamp("2020-06-01")] == {"A", "NEW", "OLD"}
    assert mem[pd.Timestamp("2020-01-01")] == {"A", "OLD"}


def test_surveillance_intervals_and_flags():
    ev = pd.DataFrame({"id": ["S"] * 3, "measure": ["GSM"] * 3, "stage": ["I", "II", ""],
                       "event": ["IN", "STAGE_CHANGE", "OUT"],
                       "effective_date": pd.to_datetime(["2019-01-01", "2019-03-01", "2019-06-01"])})
    iv = X.surveillance_intervals(ev)
    assert list(iv["stage"]) == ["I", "II"] and iv["end"].iloc[-1] == pd.Timestamp("2019-06-01")
    f = X.surveillance_at(iv, ["2018-12-01", "2019-04-01", "2019-07-01"])
    now = f[f["any_now"]]
    assert len(now) == 1 and now["gsm"].iloc[0] and now["start_date"].iloc[0] == pd.Timestamp("2019-04-01")


def test_pledge_asof_has_reporting_lag():
    d = pd.DataFrame({"id": ["S", "S"], "quarter_end": pd.to_datetime(["2019-03-31", "2019-06-30"]),
                      "promoter_holding_pct": [50.0, 50.0], "promoter_pledged_pct_of_promoter": [20.0, np.nan],
                      "promoter_pledged_pct_of_total": [np.nan, 30.0]})
    r = X.pledge_at(d, ["2019-07-15", "2019-08-15"]).set_index("start_date")
    assert r.loc["2019-07-15", "quarter_end"] == pd.Timestamp("2019-03-31")     # June filing not yet known
    assert r.loc["2019-07-15", "pledged_of_total"] == 10.0
    assert r.loc["2019-08-15", "pledged_of_promoter"] == 60.0


def test_vectorised_gbm_matches_scalar():
    nu, sd, b, H = 0.0003, 0.025, 0.5, 252
    v = F.gbm_fp(np.array([nu]), np.array([sd]), np.array([sd]), b, H)[0]
    assert abs(v - first_passage_prob(nu, sd, b, H, discrete=True)) < 1e-12


def test_q_sigma_iid_close_to_daily_sd():
    x = np.random.default_rng(3).normal(0, 0.02, 50_000)
    assert abs(F.q_sigma(x, 21) / x.std() - 1) < 0.05


def test_iid_bootstrap_close_to_gbm_for_normal_returns():
    rng = np.random.default_rng(4)
    x = rng.normal(0, 0.02, 5000)
    x -= x.mean()
    p = F.bootstrap_hits([x], [0.7], 252, 1, 4000, rng)[0, 0]
    g = F.gbm_fp(np.zeros(1), np.array([x.std()]), np.array([x.std()]), 0.7, 252)[0]
    assert abs(p - g) < 0.03


def test_norm_name_strips_industry_and_initials():
    assert X.norm_name("Jindal Iron & Steel Co. Ltd. Steel & Steel Products") == X.norm_name("JINDAL IRON & STEEL CO. LTD.")
    assert X.norm_name("D L F LTD.") == X.norm_name("DLF Limited") == "dlf"
    assert X.norm_name("SAMVARDHANA MOTHERSON INTL. LTD.") == X.norm_name("Samvardhana Motherson International Ltd.")


def test_entry_exit_events_make_intervals():
    ev = pd.DataFrame({"id": ["S", "S"], "measure": ["ASM_LT", "ASM_LT"], "stage": ["Stage 1", ""],
                       "event": ["ENTRY", "EXIT"], "effective_date": pd.to_datetime(["2020-01-01", "2020-02-01"])})
    iv = X.surveillance_intervals(ev)
    assert len(iv) == 1 and iv["end"].iloc[0] == pd.Timestamp("2020-02-01")
    f = X.surveillance_at(iv, ["2020-01-15", "2020-06-01"]).set_index("start_date")
    assert f.loc["2020-01-15", "asm"] and f.loc["2020-01-15", "any_now"]
    assert not f.loc["2020-06-01", "any_now"] and f.loc["2020-06-01", "any_12m"]
