"""Gated diffusion: protocol codes, force, region R, exact chain committor vs quadrature and Monte Carlo, SDE
reference, AMS, the damage edit (a guide shifted on one region), the chosen setting."""
import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from scipy import integrate
from scipy.special import ndtr

from studies.rare_events import gated_diffusion as g
from studies.rare_events import four_well

# A short, noisy version (500 steps, p of a few percent) so the references and Monte Carlo run in seconds.
SMALL = g.KickWell(eps=0.3, k=40.0, d=0.4, g0=4.0, gap2=0.5, gate=(0.2, 0.4), horizon=1.0, dt=2e-3)
RELEASE = g.KickWell(eps=0.3, variant="release", k=40.0, d=0.2, ktrap=80.0, gap2=0.3, gate=(0.2, 0.3), horizon=1.0,
                     dt=2e-3)
LOADED = g.KickWell(eps=0.3, k=40.0, d=0.4, g0=4.0, gap2=0.5, gate=(0.3, 0.5), horizon=1.0, dt=2e-3,
                    load=(0.06, 0.2))
DX = 0.005


@pytest.fixture(scope="module")
def ref():
    return g.references(SMALL, dx=DX, sde=True)


def test_protocol_codes_force_and_phases():
    codes = SMALL.step_tilts()
    t = np.arange(SMALL.steps)*SMALL.dt
    assert np.array_equal(codes, SMALL.tilt(t))
    assert codes[99] == 0 and codes[100] == 1 and codes[199] == 1 and codes[200] == 0
    rel = RELEASE.step_tilts()
    assert np.array_equal(rel, RELEASE.tilt(t)) and rel[99] == 0 and rel[100] == 1 and rel[-1] == 1
    assert list(g.phase_index(SMALL, [0.0, 0.199, 0.2, 0.399, 0.4, 1.0])) == [0, 0, 1, 1, 2, 2]
    # the static force vanishes at the wells and ridges, is continuous, and the kick adds g0 everywhere
    pts = np.array([SMALL.a, SMALL.b1, SMALL.m, SMALL.b2, SMALL.c])
    assert np.allclose(SMALL.force(pts, 0), 0.0, atol=1e-12)
    assert np.allclose(SMALL.force(pts, 1), SMALL.g0)
    xs = np.linspace(-2, 3, 5001)
    assert np.max(np.abs(np.diff(SMALL.force(xs, 0)))) < 1.1*SMALL.k*(xs[1] - xs[0])
    assert SMALL.force(SMALL.a + 0.01, 0) == pytest.approx(-SMALL.k*0.01)           # well: restoring
    assert SMALL.force(SMALL.b1 + 0.01, 0) == pytest.approx(SMALL.k*0.01)           # ridge: repelling
    assert SMALL.force(SMALL.a - 0.3, 0) == pytest.approx(SMALL.k*0.3)              # confining on the far left
    # ridge 1 during the kick is gate_nats * eps above the tilted well
    lo, hi = SMALL.a + SMALL.g0/SMALL.k, SMALL.b1 - SMALL.g0/SMALL.k
    height = -integrate.quad(lambda x: float(SMALL.force(x, 1)), lo, hi)[0]
    assert height/SMALL.eps == pytest.approx(SMALL.gate_nats, rel=1e-6)
    bx, by = SMALL.drift(np.array([-1.0, 0.3]), np.array([0.5, -0.2]), 1)
    assert np.allclose(by, [-SMALL.ky*0.5, SMALL.ky*0.2]) and bx[0] == pytest.approx(SMALL.g0)   # y is passive
    # release: a trap before g1, no well at a afterwards
    assert RELEASE.force(RELEASE.a + 0.05, 0) == pytest.approx(-RELEASE.ktrap*0.05)
    assert RELEASE.force(RELEASE.a, 1) < 0 and RELEASE.force(RELEASE.b1 + 0.01, 1) > 0


def test_region_and_control():
    lo, hi = SMALL.band
    assert lo == pytest.approx(SMALL.a + SMALL.g0/SMALL.k + 2*math.sqrt(SMALL.eps/SMALL.k)) and hi == SMALL.b1
    mid = 0.5*(lo + hi)
    S = np.array([[mid, 0.0, 0.3], [mid, 0.0, 0.1], [mid, 0.0, 0.4], [lo - 0.01, 0.0, 0.3], [hi + 0.01, 0.0, 0.3],
                  [mid, 1.5, 0.2]])
    assert g.bottleneck(SMALL, S).tolist() == [True, False, False, False, False, True]
    assert np.array_equal(g.bottleneck(SMALL, S), g.region(SMALL, "R", *S.T))
    edge = g.control_edge(SMALL, 4)
    assert edge == pytest.approx(SMALL.centre - SMALL.sigma_a)
    assert g.region(SMALL, "control", [edge - 0.01, edge + 0.01, edge - 0.01], 0.0, [0.3, 0.3, 0.5], 4).tolist() == \
        [True, False, False]
    F = g.features(SMALL, S[:, 0], S[:, 1], S[:, 2])
    assert F.shape == (6, 6) and F[0, 3] == 0.0 and F[0, 4] == pytest.approx(0.1) and F[1, 3] == pytest.approx(0.1)


def test_chain_committor_is_exact(ref):
    q = ref["committor"]
    N, dt, s, thr = SMALL.steps, SMALL.dt, SMALL.noise_scale, SMALL.threshold
    assert np.allclose(q.t, dt*np.arange(N + 1)) and q.log_q.shape[0] == N + 1
    step = lambda x, code: x + SMALL.force(x, code)*dt
    for x in (thr - 0.08, thr - 0.02, thr + 0.03, SMALL.b2):
        one = ndtr((step(x, 0) - thr)/s)                               # one step left: closed form
        assert q.q(x, 0.3, (N - 1)*dt) == pytest.approx(one, rel=2e-3, abs=1e-300)
        mu = step(x, 0)                                                # two steps left: one quadrature
        two = integrate.quad(lambda z: math.exp(-0.5*((z - mu)/s)**2)/(s*math.sqrt(2*math.pi))
                             * ndtr((step(z, 0) - thr)/s), mu - 9*s, mu + 9*s, epsabs=0, epsrel=1e-10)[0]
        assert q.q(x, -0.7, (N - 2)*dt) == pytest.approx(two, rel=2e-3)
    # the committor is a martingale across the window's opening (codes change there), checked by quadrature
    n = int(round(SMALL.gate[0]/dt))
    x = SMALL.a + 0.1
    for n_, code in ((n - 1, 0), (n, 1)):
        mu = step(x, code)
        nxt = integrate.quad(lambda z: math.exp(-0.5*((z - mu)/s)**2)/(s*math.sqrt(2*math.pi))
                             * float(q.q(z, 0.0, (n_ + 1)*dt)), mu - 9*s, mu + 9*s, epsabs=0, epsrel=1e-5,
                             limit=400)[0]
        assert q.q(x, 0.0, n_*dt) == pytest.approx(nxt, rel=2e-3)
    assert q.log(0.0, 5.0, 0.3) == q.log(0.0, -5.0, 0.3)               # no y dependence
    # grid convergence, and the SDE limit is close (dt = 2e-3 here)
    assert g.references(SMALL, dx=DX/2, stride=4)["p"] == pytest.approx(ref["p"], rel=2e-3)
    assert ref["p_chain_over_p_sde"] == pytest.approx(1.0, abs=0.1)


def test_chain_p_matches_monte_carlo(ref):
    mc = g.monte_carlo(SMALL, 150_000, np.random.default_rng(1))
    assert mc["p"] > 0.005
    assert abs(mc["p"] - ref["p"]) < 4*mc["se"], (mc["p"], ref["p"], mc["se"])   # exact for the chain: no slack
    # martingale form from a state inside R at window opening
    q = ref["committor"]
    x = 0.5*sum(SMALL.band)
    n0, n1 = int(round(SMALL.gate[0]/SMALL.dt)), int(round(0.5/SMALL.dt))
    mg = g.monte_carlo(SMALL, 100_000, np.random.default_rng(2), start=(x, 0.2), step0=n0, q_end=q, step1=n1)
    assert abs(mg["p"] - float(q.q(x, 0.2, SMALL.gate[0]))) < 4*mg["se"]


def test_release_variant_reference():
    r = g.references(RELEASE, dx=DX)
    mc = g.monte_carlo(RELEASE, 150_000, np.random.default_rng(3))
    assert 1e-3 < r["p"] < 0.1 and abs(mc["p"] - r["p"]) < 4*mc["se"]


def test_loading_phase():
    codes = LOADED.step_tilts()
    t = np.arange(LOADED.steps)*LOADED.dt
    assert np.array_equal(codes, LOADED.tilt(t))
    assert codes[29] == 2 and codes[30] == 3 and codes[99] == 3 and codes[100] == 0 and codes[150] == 1
    assert codes[250] == 0 and LOADED.x0 == (LOADED.m, 0.0)
    assert LOADED.phases == ("load", "transfer", "before", "window", "after") and LOADED.window_phase == 3
    assert list(g.phase_index(LOADED, [0.0, 0.06, 0.2, 0.3, 0.499, 0.5])) == [0, 1, 2, 3, 3, 4]
    assert LOADED.force(LOADED.m + 0.1, 2) == pytest.approx(-LOADED.km*0.1)
    assert LOADED.force(LOADED.m, 3) == pytest.approx(-LOADED.k*(LOADED.m - LOADED.a))
    assert g.features(LOADED, [0.0], [0.0], [0.1]).shape == (1, 8)
    mid = 0.5*sum(LOADED.band)
    S = np.array([[mid, 0.0, 0.4], [mid, 0.0, 0.1], [LOADED.m, 0.0, 0.03], [LOADED.m, 0.0, 0.6]])
    assert g.bottleneck(LOADED, S).tolist() == [True, False, False, False]
    assert g.region(LOADED, "pre_gate", *S.T).tolist() == [False, True, True, False]
    assert g.region(LOADED, "basin_m", *S.T).tolist() == [False, False, False, True]   # not the loading trap
    # exact for the chain with the extra protocol codes, and the same committor once the transfer has ended
    r = g.references(LOADED, dx=DX)
    mc = g.monte_carlo(LOADED, 150_000, np.random.default_rng(4))
    assert abs(mc["p"] - r["p"]) < 4*mc["se"], (mc["p"], r["p"], mc["se"])
    plain = g.references(g.replace(LOADED, load=None), dx=DX)["committor"]
    x = np.linspace(-1.3, 1.5, 15)
    assert np.allclose(r["committor"].log(x, 0.0, 0.25), plain.log(x, 0.0, 0.25))
    with pytest.raises(ValueError):
        g.KickWell(load=(0.5, 1.2))            # the transfer must end before the window opens


def test_ams_harvest_and_damage_edit(ref):
    q = ref["committor"]
    values = [four_well.ams(SMALL, 50, q, np.random.default_rng(10 + i), kill=0.1).value for i in range(8)]
    assert 0.6 < np.mean(values)/ref["p"] < 1.6
    h = g.harvest_states(SMALL, q, np.random.default_rng(3), runs=1, n=30, kill=0.1, keep=0.05)
    rep = g.share_report(SMALL, h["states"])
    assert rep["states"] > 100 and 0.0 <= rep["bottleneck"] <= rep["window_all"] <= 1.0
    pc = g.pick_control(SMALL, h["states"])
    assert 0 <= pc["control_j"] < len(g.LADDER) and pc["r_share"] == rep["bottleneck"]
    S = h["states"]
    edited = g.RegionShift(q, SMALL, "R", -5.0)(S[:, 0], S[:, 1], S[:, 2])
    base = q(S[:, 0], S[:, 1], S[:, 2])
    inside = g.bottleneck(SMALL, S)
    assert np.allclose(edited[inside], base[inside] - 5.0) and np.array_equal(edited[~inside], base[~inside])
    none = {"within_2x": 0.9, "median": 1.0}
    assert g.breaks(none, {"within_2x": 0.75, "median": 0.9}) and g.breaks(none, {"within_2x": 0.9, "median": 0.5})
    assert not g.breaks(none, {"within_2x": 0.8, "median": 0.6})
    a = g.ams_runs(SMALL, q, range(2), n=30, kill=0.1, key=("t",))
    b = g.ams_runs(SMALL, q, range(2), n=30, kill=0.1, key=("t",))
    assert [r["value"] for r in a] == [r["value"] for r in b]          # keyed streams give common random numbers


def test_chosen_setting():
    m = g.chosen_model()
    assert m.variant == g.CHOSEN["variant"] and g.CONTROL_J is not None
    r = g.references(m)
    assert g.P_RANGE[0] <= r["p"] <= g.P_RANGE[1]
    assert r["p"] == pytest.approx(g.P_CHOSEN, rel=1e-3)
    assert m.k*m.dt <= 0.15 and m.band[0] < m.band[1]
    sc = g.damage_score("R-5", q=r["committor"], model=m)
    x = 0.5*sum(m.band)
    assert sc(x, 0.0, m.gate[0]) == pytest.approx(float(r["committor"](x, 0.0, m.gate[0])) - 5.0)
    ctl = g.damage_score("control-5", q=r["committor"], model=m)
    xc = g.control_edge(m, g.CONTROL_J) - 0.01
    assert ctl(xc, 0.0, m.gate[0]) == pytest.approx(float(r["committor"](xc, 0.0, m.gate[0])) - 5.0)
    assert ctl(x, 0.0, m.gate[0]) == pytest.approx(float(r["committor"](x, 0.0, m.gate[0])))
    # the optional loading phase leaves p and the committor from the end of the transfer on unchanged
    ml = g.chosen_model(preload=True)
    rl = g.references(ml)
    assert ml.x0[0] == ml.m and rl["p"] == pytest.approx(g.P_CHOSEN, rel=1e-3)
    xs = np.linspace(-1.2, 1.2, 9)
    assert np.allclose(rl["committor"].log(xs, 0.0, 0.9), r["committor"].log(xs, 0.0, 0.9))
