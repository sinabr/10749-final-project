"""16-site chain: seeded slow check that AMS is unbiased on the chosen design at raised noise (eps = 0.03), against
a plain Monte Carlo estimate p = 7.81e-4 from 4.4e6 paths (3,436 hits). Skipped unless CHAIN16_SLOW=1 (about 100 AMS
runs, several minutes on one core)."""
import math
import os

import pytest

np = pytest.importorskip("numpy")

from studies.rare_events import chain16 as A

P_REF, P_REF_HITS = 7.81e-4, 3436


@pytest.mark.skipif(os.environ.get("CHAIN16_SLOW") != "1", reason="slow; set CHAIN16_SLOW=1")
def test_ams_unbiased_against_mc_at_eps_003():
    env = A.make_env(eps=0.03)
    vals = np.array([A.ams(env, 200, A.Mean(), A.rng("slow-test-e003", rep), kill=0.05).value
                     for rep in range(100)])/P_REF
    se = math.sqrt(vals.var(ddof=1)/len(vals) + vals.mean()**2/P_REF_HITS)
    assert abs(vals.mean() - 1) < 3*se, (vals.mean(), se)
    assert np.mean(vals == 0) <= 0.05
