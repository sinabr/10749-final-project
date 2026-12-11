"""Mueller-Brown reproduction: the system, stopped segments, the Ito residual loss on hitting-time segments against
a transcription of the authors' loss, the finite-difference reference committor (closed-form radial case,
refinement, Mueller-Brown boundary values), the data split, the training loop end to end, and the AMS estimator."""
import math

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from studies.rare_events import mueller_brown_check as pg, ito_residual as ito


def test_potential_minima_and_gradient():
    assert abs(pg.potential(*pg.R_C) - (-146.70)) < 0.01
    assert abs(pg.potential(*pg.P_C) - (-108.17)) < 0.01
    gx, gy = pg.grad_potential(*pg.R_C)
    assert abs(gx) < 0.05 and abs(gy) < 0.05
    rng = np.random.default_rng(0)
    X = rng.uniform([-1.5, -0.3], [1.1, 1.9], (50, 2))
    e = 1e-6
    fx = (pg.potential(X[:, 0] + e, X[:, 1]) - pg.potential(X[:, 0] - e, X[:, 1]))/(2*e)
    fy = (pg.potential(X[:, 0], X[:, 1] + e) - pg.potential(X[:, 0], X[:, 1] - e))/(2*e)
    gx, gy = pg.grad_potential(X[:, 0], X[:, 1])
    assert np.allclose(gx, fx, rtol=1e-6, atol=1e-5) and np.allclose(gy, fy, rtol=1e-6, atol=1e-5)
    sx, sy = pg._grad_scalar(*X[3])
    assert abs(sx - gx[3]) < 1e-9 and abs(sy - gy[3]) < 1e-9


def test_em_chain_matches_vectorized_step():
    T = pg.em_chain(pg.P_C, 50, np.random.default_rng(2), chunk=7)
    G = np.random.default_rng(2).standard_normal((7, 2))       # the first chunk's Gaussians
    x = pg.P_C.copy()
    for l in range(7):
        gx, gy = pg.grad_potential(*x)
        x = x - pg.DT*np.array([gx, gy]) + pg.NOISE*G[l]
        assert np.allclose(T[l + 1], x, atol=1e-10)
    assert T.shape == (51, 2) and np.isfinite(T).all()


def test_short_trajs_stop_freeze_and_increments():
    rng = np.random.default_rng(3)
    starts = np.array([pg.R_C + [0.105, 0.0], pg.P_C + [0.0, 0.102]] + [[-0.05, 0.47]]*20)
    X, G, length, hit = pg.short_trajs(starts, 200, rng)
    for k in range(len(starts)):
        n = length[k]
        if not np.isnan(hit[k]):
            assert (pg.in_R(X[k, n]) or pg.in_P(X[k, n])) and hit[k] == float(pg.in_P(X[k, n]))
            assert np.all(X[k, n:] == X[k, n]) and np.all(G[k, n:] == 0)
            assert not (pg.in_R(X[k, :n]) | pg.in_P(X[k, :n])).any()
        else:
            assert n == 200
        gx, gy = pg.grad_potential(X[k, :n, 0], X[k, :n, 1])
        inc = X[k, 1:n + 1] - X[k, :n] + pg.DT*np.column_stack([gx, gy])
        assert np.allclose(inc, pg.NOISE*G[k, :n], atol=1e-12)
    assert np.sum(~np.isnan(hit)) >= 2        # the two starts next to R and P stop


def test_ito_residual_equals_authors_log_loss_on_stopped_segments():
    """The adapter + ito_residual.residual_terms is the authors' log_ito_loss_term (their padding and masked net)."""
    rng = np.random.default_rng(4)
    starts = np.concatenate([[pg.R_C + [0.11, 0.0], pg.P_C + [0.0, 0.11]], pg.uniform_starts(30, rng)])
    L = 40
    X, G, length, hit = pg.short_trajs(starts, L, rng)
    data = pg.Data(X, G, length, hit, L, len(starts))
    seg = data.segments(np.arange(len(starts)))
    f = rng.uniform(0.02, 0.98, (len(starts), L + 1))
    gf = rng.normal(0, 3, (len(starts), L + 1, 2))
    for eps in (0.01, 0.1, 1e-5):
        with pg.seg_len(L):
            mine = ito.residual_terms(pg._MB, f, gf, seg, eps=eps)
        theirs = pg.authors_log_residual(f, gf, X, G, length, hit, eps)
        assert np.allclose(mine, theirs, rtol=1e-10, atol=1e-12)
    assert ito.L_SEG == 100                      # restored


def test_id_residual_and_torch_path_agree_with_numpy():
    rng = np.random.default_rng(5)
    L = 30
    X, G, length, hit = pg.short_trajs(pg.uniform_starts(20, rng), L, rng)
    data = pg.Data(X, G, length, hit, L, 20)
    net = pg.make_net(0)
    idx = np.arange(20)
    r = pg.residuals(net, data, idx, "ln", 0.01, False).detach().numpy()
    Xt = torch.tensor(X, dtype=torch.float32, requires_grad=True)
    z = net(Xt).squeeze(-1)
    gz = torch.autograd.grad(z.sum(), Xt)[0].double().numpy()
    f = torch.sigmoid(z.double()).detach().numpy()
    gf = (f*(1 - f))[..., None]*gz
    assert np.allclose(r, pg.authors_log_residual(f, gf, X, G, length, hit, 0.01), rtol=1e-6)
    ri = pg.residuals(net, data, idx, "id", 0.0, False).detach().numpy()
    fe = f.copy()
    for k in range(20):
        if not np.isnan(hit[k]):
            fe[k, length[k]] = hit[k]
    mart = np.array([np.sum(gf[k, :length[k]]*pg.NOISE*G[k, :length[k]]) for k in range(20)])
    assert np.allclose(ri, (fe[np.arange(20), length] - f[:, 0] - mart)**2, rtol=1e-6, atol=1e-12)


def test_reference_solver_radial_closed_form_and_second_order():
    from scipy.special import expi
    c = 40.0                                    # V = c r^2, beta c = 2

    def pot(x, y):
        return c*((np.asarray(x) - 0.03)**2 + (np.asarray(y) + 0.02)**2)

    C = np.array([0.03, -0.02])
    r1, r2 = 0.5, 1.5
    circles = [(C, r1, 0.0, True), (C, r2, 1.0, False)]
    a = pg.BETA*c

    def exact(r):
        return (expi(a*r**2) - expi(a*r1**2))/(expi(a*r2**2) - expi(a*r1**2))

    th = np.linspace(0, 2*np.pi, 13)[:-1]
    errs = []
    for h in (0.05, 0.025):
        xs, ys, unk, Q, QB = pg.solve_committor(pot, (-1.7, 1.7, -1.7, 1.7), h, circles)
        assert np.abs(Q + QB - 1)[unk].max() < 1e-9
        from scipy.interpolate import RegularGridInterpolator
        it = RegularGridInterpolator((xs, ys), Q)
        e = 0.0
        for r in (0.75, 1.0, 1.25):
            P = C + r*np.column_stack([np.cos(th), np.sin(th)])
            e = max(e, np.abs(it(P) - exact(r)).max())
        errs.append(e)
    assert errs[0] < 0.02 and errs[1] < errs[0]/2.5       # second order: about 4x per halving


def test_mb_reference_boundary_values_and_refinement():
    circles = [(pg.R_C, pg.RAD, 0.0, True), (pg.P_C, pg.RAD, 1.0, True)]
    refs = {}
    for h in (0.04, 0.02):
        xs, ys, unk, Q, QB = pg.solve_committor(pg.potential, pg.REF_BOX, h, circles)
        assert Q[unk].min() >= -1e-12 and Q[unk].max() <= 1 + 1e-12
        refs[h] = pg.RefCommittor(xs, ys, Q, QB, h)
    th = np.linspace(0, 2*np.pi, 9)[:-1]
    ring = lambda C, d: C + (pg.RAD + d)*np.column_stack([np.cos(th), np.sin(th)])
    for h, ref in refs.items():
        q_near_R = ref.q(ring(pg.R_C, 1e-4))
        lq, l1q = ref.logs(ring(pg.P_C, 1e-4))
        assert q_near_R.max() < 1e-3 and np.exp(l1q).max() < 1e-2
        lqR = ref.logs(ring(pg.R_C, 0.02))[0]
        lqR2 = ref.logs(ring(pg.R_C, 0.04))[0]
        assert np.all(lqR2 > lqR)               # q grows away from R
    probe = np.random.default_rng(6).uniform([-1.4, -0.2], [1.0, 1.8], (300, 2))
    probe = probe[~(pg.in_R(probe) | pg.in_P(probe))]
    d = np.abs(refs[0.04].q(probe) - refs[0.02].q(probe)).max()
    assert d < 0.05


def test_reference_is_near_minimizer_of_the_loss():
    """On uniform-start segments the reference committor has a lower mean Ito-log loss than steepened/flattened or
    shifted versions of itself (the implementation check of the Ito residual loss, on Mueller-Brown)."""
    circles = [(pg.R_C, pg.RAD, 0.0, True), (pg.P_C, pg.RAD, 1.0, True)]
    xs, ys, unk, Q, QB = pg.solve_committor(pg.potential, pg.REF_BOX, 0.01, circles)
    ref = pg.RefCommittor(xs, ys, Q, QB, 0.01)
    rng = np.random.default_rng(7)
    L = 50
    X, G, length, hit = pg.short_trajs(pg.uniform_starts(1500, rng), L, rng)
    seg = pg.Data(X, G, length, hit, L, 1500).segments(np.arange(1500))
    P = X.reshape(-1, 2)
    e = 1e-4

    def fam(s, c):
        def logf_fn(Y):
            lq, l1q = ref.logs(Y)
            return (1 + s)*lq + c
        f = np.exp(np.minimum(logf_fn(P), -1e-12))
        gx = (np.exp(np.minimum(logf_fn(P + [e, 0]), -1e-12)) - np.exp(np.minimum(logf_fn(P - [e, 0]), -1e-12)))/(2*e)
        gy = (np.exp(np.minimum(logf_fn(P + [0, e]), -1e-12)) - np.exp(np.minimum(logf_fn(P - [0, e]), -1e-12)))/(2*e)
        bad = pg.in_R(P) | pg.in_P(P)
        f[bad] = 0.5
        gx[bad] = gy[bad] = 0.0
        with pg.seg_len(L):
            r = ito.residual_terms(pg._MB, f.reshape(1500, L + 1), np.stack([gx, gy], -1).reshape(1500, L + 1, 2),
                                  seg, eps=0.01)
        return float(np.mean(r))

    base = fam(0.0, 0.0)
    for s, c in ((0.3, 0.0), (-0.3, 0.0), (0.0, -0.7)):
        assert fam(s, c) > base


def test_split_sizes_and_disjoint():
    data = pg.make_data("unif", 200, 0)
    assert len(data) == 2*data.K == 1600
    tr, val, test, _ = pg.split(data, 3)
    assert len(tr) == len(val) == data.K//2 and len(test) == data.K
    assert len(np.unique(np.concatenate([tr, val, test]))) == len(data)
    tr2, *_ = pg.split(data, 3)
    assert np.array_equal(tr, tr2)


def test_training_end_to_end_tiny():
    rng = np.random.default_rng(8)
    L = 20
    X, G, length, hit = pg.short_trajs(pg.uniform_starts(80, rng), L, rng)
    data = pg.Data(X, G, length, hit, L, 40)
    r = pg.train_authors(data, "ln", 0.01, 10, 0, 0, max_epochs=3)
    assert r["epochs"] == 3 and np.isfinite(r["test_loss"]) and len(r["weights"]) == 3
    z = pg.mlp_logit(r["weights"], X[:5, 0])
    net = pg.make_net(0)
    assert z.shape == (5,)
    r2 = pg.train_ito_settings(data, 1e-8, 1)
    assert np.isfinite(r2["test_loss"]) and r2["epochs"] <= ito.MAX_EPOCHS
    del net


def test_metrics_match_definitions():
    rng = np.random.default_rng(9)
    q = rng.uniform(1e-4, 1 - 1e-4, 1000)
    z = np.log(q/(1 - q)) + rng.normal(0, 0.3, 1000)
    chi = 1/(1 + np.exp(-z))
    rm, lr = pg.metrics(np.log(q), np.log1p(-q), z)
    assert abs(rm - np.sqrt(np.mean((q - chi)**2))) < 1e-12
    assert abs(lr - np.sqrt(np.mean((np.log(q) - np.log(chi))**2 + (np.log1p(-q) - np.log(1 - chi))**2))) < 1e-9


def test_units_cover_each_training_once():
    costs = {n: 1.0 + len(n) for n in pg.SETTINGS}
    seen = [u for t in range(pg.N_TASKS) for u in pg.task_units(t, costs=costs)]
    n100 = sum(s["group"] not in ("pahp", "eps") for s in pg.SETTINGS.values())
    assert len(seen) == len(set(seen)) == n100*100 + (len(pg.SETTINGS) - n100)*10
    assert set(seen) == set(pg.units())


def test_unit_files_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("RARE_EVENTS_OUT", str(tmp_path))
    monkeypatch.setattr(pg, "make_data", lambda kind, L, d: pg.Data(*pg.short_trajs(pg.uniform_starts(40, np.random.default_rng(0)), 10, np.random.default_rng(1)), 10, 20))
    pg._DATA_CACHE.clear()
    pg._save_unit("boltz-ln01-L10", 0, 0, lambda s: None, max_epochs=2)
    pg._save_unit("pahpeps-boltz-L100", 0, 0, lambda s: None, max_epochs=2)
    r = __import__("json").loads(pg.unit_path("boltz-ln01-L10", 0, 0).read_text())
    assert r["setting"] == "boltz-ln01-L10" and r["epochs"] == 2 and pg.unit_cost("boltz-ln01-L10") == r["seconds"]
    pg._DATA_CACHE.clear()


def test_ams_paths_end_in_P_and_estimate_in_range():
    """Structural checks of AMS on Mueller-Brown, started from exits of a wider circle: all final paths end in P
    and the estimate lies in (0, 1)."""
    circles = [(pg.R_C, pg.RAD, 0.0, True), (pg.P_C, pg.RAD, 1.0, True)]
    xs, ys, unk, Q, QB = pg.solve_committor(pg.potential, pg.REF_BOX, 0.02, circles)
    ref = pg.RefCommittor(xs, ys, Q, QB, 0.02)
    rng = np.random.default_rng(10)
    x0 = pg.exit_points(10, rng, sigma=3.0)
    assert np.all(np.hypot(*(x0 - pg.R_C).T) > 0.3)
    res = pg.ams(ref.q, x0, 1, rng)
    assert 0 < res["p"] < 1
    assert all(pg.in_P(p[-1]) for p in res["paths"])
    assert all(not (pg.in_R(p[:-1]) | pg.in_P(p[:-1])).any() for p in res["paths"])
