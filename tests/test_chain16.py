"""16-site stochastic Allen-Cahn chain: learner interface, fast Monte Carlo kernel, AMS, hand-built guides, routes."""
import pytest

np = pytest.importorskip("numpy")

from studies.rare_events import chain16 as ac
from studies.rare_events import chain16_mc as mc

PULSES = (ac.Pulse(4, 2.5, 0.3, 0.5), ac.Pulse(11, 2.5, 0.5, 0.7))
# Short, noisy chain: p of a few percent so Monte Carlo is quick.
SMALL = ac.Spec(kappa=2.0, eps=0.35, h=0.3, t_bias=0.3, pulses=PULSES, steps=150, threshold=-0.3)


class FixedNoise:
    """Generator stand-in feeding the Monte Carlo kernel a given (steps, B, d) noise array in its (d, B) layout."""

    def __init__(self, Z):
        self.Z, self.i = Z, 0

    def standard_normal(self, out):
        out[:] = self.Z[self.i].T
        self.i += 1


def env_paths(env, Z):
    X = env.reset(Z.shape[1])
    traj = [X]
    for s in range(env.steps):
        X = env.advance(X, s, None, Z[s])
        traj.append(X)
    return np.stack(traj, axis=1)


@pytest.mark.parametrize("bc", ["neumann", "periodic"])
def test_drift_is_allen_cahn_with_forcing(bc):
    sp = ac.Spec(kappa=1.7, eps=0.2, h=0.25, t_bias=0.3, pulses=PULSES, steps=100, bc=bc)
    F = ac._hidden(sp)
    G = sp.forcing()
    r = np.random.default_rng(0)
    X = r.normal(size=(7, sp.d))
    for s in (0, 35, 45, 60, 99):
        want = np.empty_like(X)
        for i in range(sp.d):
            if bc == "periodic":
                lap = X[:, (i + 1) % sp.d] + X[:, i - 1] - 2*X[:, i]
            else:
                lap = X[:, min(i + 1, sp.d - 1)] + X[:, max(i - 1, 0)] - 2*X[:, i]
            want[:, i] = sp.kappa*lap + X[:, i] - X[:, i]**3 + G[s, i]
        assert np.allclose(F(X, s), want, atol=1e-12)
    # forcing: bias from t_bias, pulse profile 0.5/1/0.5 around each centre while on
    assert np.allclose(G[:30], 0) and np.allclose(G[70:], sp.h)
    assert np.isclose(G[35, 4], sp.h + 2.5) and np.isclose(G[35, 3], sp.h + 1.25) and np.isclose(G[35, 11], sp.h)
    assert np.isclose(G[55, 11], sp.h + 2.5) and np.isclose(G[55, 4], sp.h)
    assert sp.gate_steps() == (30, 70)
    ph = sp.phases()
    assert ph[29] == 0 and ph[30] == 1 and ph[69] == 1 and ph[70] == 2 and len(ph) == sp.steps + 1
    with pytest.raises(ValueError):
        ac.Spec(h=0.4)


def test_env_hides_the_spec_and_advance_reveals_only_the_step():
    env = ac.Env(SMALL)
    assert not hasattr(env, "__dict__")
    for name in ("spec", "kappa", "eps", "pulses", "forcing", "drift", "G"):
        assert not hasattr(env, name)
    # Documented in chain16: advance with zero noise and zero control gives X + F(X, t) dt, i.e. the drift.
    F = ac._hidden(SMALL)
    X = np.random.default_rng(1).normal(size=(5, SMALL.d))
    assert np.allclose((env.advance(X, 40, None, np.zeros_like(X)) - X)/env.dt, F(X, 40), atol=1e-10)
    u = np.ones_like(X)
    assert np.allclose(env.advance(X, 40, u, np.zeros_like(X)) - env.advance(X, 40, None, np.zeros_like(X)),
                       env.dt*u)
    assert np.isclose(env.noise_scale, np.sqrt(2*SMALL.eps*SMALL.dt))
    assert np.allclose(env.reset(3), -1.0) and env.phase(np.array([0, 35, 100])).tolist() == [0, 1, 2]


def test_mc_kernel_matches_env_path_for_path_and_tracks_routes():
    env = ac.Env(SMALL)
    B = 400
    Z = np.random.default_rng(2).standard_normal((SMALL.steps, B, SMALL.d))
    traj = env_paths(env, Z)
    o = mc.batch(SMALL, B, FixedNoise(Z))
    fail = env.failed(traj[:, -1])
    assert o["hits"] == int(fail.sum()) > 5
    assert np.allclose(o["final"], traj[fail, -1], atol=1e-9)
    assert np.array_equal(o["last_nonpos"], ac.last_nonpos_of(traj[fail]))
    site, step = ac.seed_of(o["last_nonpos"], o["final"])
    assert np.all(o["final"][np.arange(len(site)), site] > 0)
    # the seed stays positive from its up-crossing to the horizon
    for i, (j, s) in enumerate(zip(site, step)):
        assert np.all(traj[fail][i, s:, j] > 0) and traj[fail][i, s - 1, j] <= 0
    labels = ac.route_label(SMALL, site, step)
    assert all(l.split("/")[0] in ("p0", "p1", "end", "bulk") for l in labels)


def test_periodic_kernel_matches_env():
    sp = ac.Spec(kappa=1.0, eps=0.4, h=0.3, t_bias=0.2, pulses=PULSES, steps=80, threshold=-0.5, bc="periodic")
    env = ac.Env(sp)
    Z = np.random.default_rng(3).standard_normal((sp.steps, 100, sp.d))
    traj = env_paths(env, Z)
    o = mc.batch(sp, 100, FixedNoise(Z))
    assert o["hits"] == int(env.failed(traj[:, -1]).sum())
    assert np.allclose(o["final"], traj[env.failed(traj[:, -1]), -1], atol=1e-9)


def test_max_subarray_and_domains():
    r = np.random.default_rng(4)
    X = r.normal(size=(200, 16))
    brute = np.array([max(x[a:b + 1].sum() for a in range(16) for b in range(a, 16)) for x in X])
    assert np.allclose(ac.max_subarray(X), brute)
    x = -np.ones(16)
    x[3:7] = 1
    x[10] = 1
    assert np.isclose(ac.max_subarray(x[None])[0], 4.0) and ac.n_domains(x[None])[0] == 2
    assert np.isclose(ac.Domain()(np.ones((2, 3, 16)), np.zeros((2, 3))).max(), 16)
    g = ac.GatedMean(0.5)
    assert g(np.zeros((1, 16)), np.array([0.4]))[0] == -100 and g(np.ones((1, 16)), np.array([0.5]))[0] == 1


def test_ams_matches_monte_carlo_on_an_easy_setting():
    sp = ac.Spec(kappa=2.0, eps=0.4, h=0.3, t_bias=0.3, pulses=PULSES, steps=200, threshold=0.0)
    env = ac.Env(sp)
    o = mc.run(sp, 60_000, np.random.default_rng(5))
    assert 0.002 < o["p"] < 0.1
    vals = []
    for rep in range(12):
        run = ac.ams(env, 60, ac.Domain(), np.random.default_rng(100 + rep), kill=0.1, keep_hits=True)
        vals.append(run.value)
        assert run.hits.shape[1:] == (sp.steps + 1, sp.d) and np.all(env.failed(run.hits[:, -1]))
    m, se = np.mean(vals), np.std(vals, ddof=1)/np.sqrt(len(vals))
    assert abs(m - o["p"]) < 4*np.hypot(se, o["se"])
