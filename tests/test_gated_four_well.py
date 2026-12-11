"""Gated four-well Langevin system: protocol codes, terminal layer, PDE references vs Monte Carlo, AMS."""
import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from scipy.special import log_ndtr

from studies.rare_events import gated_four_well as g
from studies.rare_events import four_well

# A short, noisy version (500 steps, p of a few percent) so the PDE and Monte Carlo run in seconds.
SMALL = g.GatedFourWell(eps=0.3, a=0.3, h0=3.0, pulse=(0.1, 0.4), gate=(0.5, 0.7), g0=5.0, horizon=1.0, dt=2e-3)
NUMERICS = dict(spacing=0.1, dtau=0.01, refine=2, tol=0.05)


@pytest.fixture(scope="module")
def ref():
    return g.references(SMALL, **NUMERICS)


def test_protocol_codes_and_drift():
    codes = SMALL.step_tilts()
    t = np.arange(SMALL.steps)*SMALL.dt
    assert np.array_equal(codes, SMALL.tilt(t))
    assert set(codes.tolist()) == {0, 1, 2}
    assert codes[49] == 0 and codes[50] == 1 and codes[199] == 1 and codes[200] == 0
    assert codes[250] == 2 and codes[349] == 2 and codes[350] == 0
    bx0, by0 = SMALL.drift(-0.7, 0.8, 0)
    bx2, by2 = SMALL.drift(-0.7, 0.8, 2)
    bx1, by1 = SMALL.drift(-0.7, 0.8, 1)
    assert bx2 - bx0 == pytest.approx(SMALL.g0*0.8) and by2 == by0      # the shear pushes right in the upper row
    assert SMALL.drift(-0.7, -0.8, 2)[0] - SMALL.drift(-0.7, -0.8, 0)[0] == pytest.approx(-SMALL.g0*0.8)
    assert bx1 == bx0 and by1 - by0 == pytest.approx(SMALL.h0)
    assert list(g.phase_index(SMALL, [0.0, 0.1, 0.399, 0.4, 0.5, 0.699, 0.7, 1.0])) == [0, 1, 1, 2, 3, 3, 4, 4]


def test_bottleneck_region():
    S = np.array([[-0.3, 0.8, 0.6], [-0.3, 0.8, 0.45], [-0.3, -0.8, 0.6], [-0.8, 0.8, 0.6], [0.1, 0.8, 0.6],
                  [-0.3, 0.8, 0.7]])
    assert g.bottleneck(SMALL, S).tolist() == [True, False, False, False, False, False]


def test_committor_is_exact_near_the_horizon(ref):
    q = ref["committor"]
    T, dt = SMALL.horizon, SMALL.dt
    x = np.array([0.2, 0.45, 0.49, 0.55])
    y = np.full(4, 0.9)
    # one step left: exactly the chain's one-step probability, not an interpolation toward the floor
    bx, _ = SMALL.drift(x, y, 0)
    want = log_ndtr((x + bx*dt - SMALL.threshold)/SMALL.noise_scale)
    assert np.allclose(q.log(x, y, np.full(4, T - dt)), np.maximum(want, q.floor))
    assert q.log(0.49, 0.9, T - dt) > -5
    # continuous where the closed form hands over to the PDE table
    edge = q.t[-1]
    assert edge == pytest.approx(T - g.TAU0)
    xn = np.array([0.2, 0.4, 0.5, 0.6])  # grid nodes (off the nodes the table is bilinear, the closed form is not)
    assert np.allclose(q.log(xn, y, np.full(4, edge - 1e-9)), q.log(xn, y, np.full(4, edge + 1e-9)), atol=1e-3)
    # the table has every PDE slice, and the gate edges are on it
    assert np.allclose(np.diff(q.t), NUMERICS["dtau"])
    for edge in (*SMALL.pulse, *SMALL.gate):
        assert np.min(np.abs(q.t - edge)) < 1e-9


def test_route_phase_split_sums_to_p(ref):
    assert ref["sum_over_p"] == pytest.approx(1.0, abs=2e-3)
    assert sum(ref["by_phase"].values()) == pytest.approx(sum(ref["split"].values()))
    assert all(v >= 0 for v in ref["by_phase"].values())
    assert ref["by_phase"]["detour/before"] < 1e-3*ref["p"]


def test_pde_matches_monte_carlo(ref):
    mc = g.monte_carlo(SMALL, 60_000, np.random.default_rng(1))
    assert mc["p"] > 0.005
    # coarse grid + O(dt) weak error: allow 12% on top of 3 standard errors
    assert abs(mc["p"] - ref["p"]) < 3*mc["se"] + 0.12*ref["p"], (mc["p"], ref["p"], mc["se"])
    gated_mc = mc["by_phase"]["detour/gate"] + mc["by_phase"]["detour/after"]
    gated_pde = ref["by_phase"]["detour/gate"] + ref["by_phase"]["detour/after"]
    assert abs(gated_mc - gated_pde) < 3*math.hypot(mc["by_phase_se"]["detour/gate"],
                                                    mc["by_phase_se"]["detour/after"]) + 0.15*gated_pde
    assert sum(mc["by_phase"].values()) == pytest.approx(mc["p"])


def test_ams_runs_with_the_gated_model(ref):
    q = ref["committor"]
    values = [four_well.ams(SMALL, 50, q, np.random.default_rng(10 + i), kill=0.1).value for i in range(8)]
    assert 0.6 < np.mean(values)/ref["p"] < 1.6
    h = g.harvest_states(SMALL, q, np.random.default_rng(3), runs=1, n=30, kill=0.1, keep=0.05)
    rep = g.share_report(SMALL, h["states"])
    assert rep["states"] > 100 and 0.0 <= rep["bottleneck"] <= rep["gate_upper_left"] <= rep["gate_window"]
