"""v11: bootstrap path probabilities agree with the closed form, and every macro used in the paper exists."""
import re

import numpy as np
from scipy.stats import norm

from ruin.config import PROJECT_ROOT
from ruin.v11.gaps import _paths_prob
from ruin.v4.forecast import gbm_fp


def test_iid_bootstrap_matches_gbm_touch_and_end():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.03, 5000)
    r = (r - r.mean()) / r.std() * 0.03
    touch, end = _paths_prob(r, {252}, 1, 40_000, rng)[252]
    assert abs(touch - float(gbm_fp(0.0, 0.03, 0.03, 0.5, 252))) < 0.01
    assert abs(end - norm.cdf(np.log(0.5) / (0.03 * 252 ** 0.5))) < 0.01
    assert touch > end


def test_paper_macros_defined():
    nums = (PROJECT_ROOT / "outputs/tables/paper/v11_numbers.tex").read_text()
    have = set(re.findall(r"csname V@(.+?)\\endcsname\{", nums))
    for f in ("main.tex", "internet_appendix.tex"):
        used = set(re.findall(r"\\V\{(.+?)\}", (PROJECT_ROOT / "paper/latex" / f).read_text()))
        assert used and used <= have, used - have
