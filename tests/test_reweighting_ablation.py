"""Reweighting ablation (phase reweighting and phase as input): weights, features at train and evaluation time,
tasks, model names."""
import pickle

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from stochsim.science.stochastic import Ensemble
from stochsim.science.stochastic.toggle import ToggleProtocol

from studies.rare_events import cluster_reweighting, reweighting_ablation as ra, gated_diffusion_learned as sd
from studies.rare_events.estimators import Problem
from studies.rare_events.learned_scores import ProtocolFeatures, TrainedScore
from studies.rare_events.switch_learned import GuardedScore

FAST = {"base": {"make": 3.0, "decay": 0.1, "bind_a": 0.2, "unbind_a": 0.01, "bind_b": 0.2, "unbind_b": 0.01}}
FAST["induced"] = dict(FAST["base"], bind_a=0.002, unbind_a=1.0)


@pytest.fixture(scope="module")
def toggle():
    protocol = ToggleProtocol(pulse_at=10.0, pulse_end=20.0, read_at=120.0, threshold=10, rates=FAST)
    problem = Problem(protocol.network, protocol.timeline(), protocol.initial_state(), condition="base")
    read = max(i for i, e in enumerate(problem.timeline.events) if type(e.operation).__name__ == "Read")
    rng = np.random.default_rng(0)
    ens = Ensemble.replicate(protocol.initial_state(), 400)
    ens.x[:, 0, :2] = rng.integers(0, 40, size=(400, 2))
    ens.t[:] = rng.uniform(0, 120, 400)
    ens.cursor[:] = rng.choice(read + 3, size=400, p=np.r_[0.9 - 0.02*(read + 1), [0.02]*(read + 1), 0.1])
    return problem, read, ens


def test_inverse_frequency_is_kbal_normalization():
    cell = np.repeat([0, 1, 2, 5], [1000, 100, 10, 1])
    w = ra.inverse_frequency(cell)
    assert w.dtype == np.float32 and abs(w.mean() - 1) < 1e-6
    raw = 1.0/np.bincount(cell)[cell]
    expect = np.minimum(raw/np.median(raw), 20.0)
    assert np.allclose(w, expect/expect.mean(), rtol=1e-6)
    by = [w[cell == c][0] for c in (0, 1, 2, 5)]
    assert np.isclose(by[1]/by[0], 10) and np.isclose(by[2]/by[0], 20) and np.isclose(by[3]/by[0], 20)  # clipped
    # balanced cells get equal total weight when nothing is clipped
    w2 = ra.inverse_frequency(np.repeat([0, 1, 2], [60, 30, 10]))
    assert np.allclose([w2[:60].sum(), w2[60:90].sum(), w2[90:].sum()], 100/3, rtol=1e-5)


def test_r1_phase_weights_depend_on_the_capped_cursor_only(toggle):
    _, read, ens = toggle
    w = ra.r1_phase_weights(ens, read)
    ph = np.minimum(ens.cursor, read + 1)
    assert abs(w.mean() - 1) < 1e-6 and w.max()/w.min() <= 20 + 1e-4
    for p in np.unique(ph):
        assert np.ptp(w[ph == p]) == 0
    assert np.array_equal(w, ra.inverse_frequency(ph))
    # kbal with a single cluster per phase is the same weighting (the arm is kbal minus its clusters)
    old = cluster_reweighting.K_CLUSTERS
    try:
        cluster_reweighting.K_CLUSTERS = 1
        assert np.allclose(cluster_reweighting.kbal_weights(ens, read, seed=0), w, rtol=1e-6)
    finally:
        cluster_reweighting.K_CLUSTERS = old


def test_r1_phase_features_append_a_one_hot_and_score_uses_them(toggle):
    problem, read, ens = toggle
    base, feats = ProtocolFeatures(problem), ra.PhaseFeatures(problem)
    idx = np.arange(len(ens))
    f = feats(ens, idx)
    assert feats.n_phases == read + 2 and feats.size == base.size + read + 2 == f.shape[1] and f.dtype == np.float32
    assert np.array_equal(f[:, :base.size], base(ens, idx))
    hot = f[:, base.size:]
    assert np.all(hot.sum(axis=1) == 1)
    assert np.array_equal(hot.argmax(axis=1), np.minimum(ens.cursor, read + 1))
    sub = np.array([5, 3, 399, 3])
    assert np.array_equal(feats(ens, sub), f[sub])
    # a trained guide built on these features evaluates them itself (as AMS calls it), also after pickling
    rng = np.random.default_rng(1)
    weights = [(rng.normal(size=(8, feats.size)), rng.normal(size=8)), (rng.normal(size=(1, 8)), rng.normal(size=1))]
    model = TrainedScore(feats, weights, f.mean(axis=0).astype(float), f.std(axis=0).astype(float) + 1e-6)
    again = pickle.loads(pickle.dumps(model))
    assert type(again.features).__module__ == "studies.rare_events.reweighting_ablation"
    assert np.allclose(model(ens, sub), model.logit(f[sub])) and np.allclose(again(ens, sub), model(ens, sub))
    guarded = GuardedScore(again, read, None)(ens, idx)
    assert np.all(guarded[ens.cursor > read] == -1e300) and np.all(np.isfinite(guarded))
    # the indicator matters: moving a state to another phase changes its guide value
    moved = ens.take(idx)
    moved.cursor[:] = np.where(ens.cursor == 0, 1, 0)
    assert not np.allclose(model(moved, idx), model(ens, idx))


def test_gated_phase_weights_and_features():
    M = sd.MODEL
    n = ra.gated_n_phases()
    assert n == len(M.edges) + 1
    rng = np.random.default_rng(2)
    t = np.concatenate([rng.uniform(0, M.horizon, 3000), [0.0, M.gate[0], M.gate[1], M.horizon]])
    S = np.column_stack([rng.normal(M.a, 0.2, len(t)), rng.normal(0, 0.1, len(t)), t])
    ph = sd.phase(t)
    w = ra.gated_phase_weights(S, seed=7)
    assert abs(w.mean() - 1) < 1e-6 and np.array_equal(w, ra.inverse_frequency(ph))
    for p in np.unique(ph):
        assert np.ptp(w[ph == p]) == 0
    f0, f = sd.features(*S.T), ra.gated_phase_features(*S.T)
    assert f.shape == (len(S), f0.shape[1] + n) and f.dtype == np.float32 and np.array_equal(f[:, :f0.shape[1]], f0)
    assert np.all(f[:, f0.shape[1]:].sum(axis=1) == 1) and np.array_equal(f[:, f0.shape[1]:].argmax(axis=1), ph)
    assert len(np.unique(ph)) == n                                   # every phase is represented


def test_gated_phase_score_matches_its_features_for_every_call_shape():
    M = sd.MODEL
    rng = np.random.default_rng(3)
    d = sd.features(0.0, 0.0, 0.0).shape[1] + ra.gated_n_phases()
    weights = [(rng.normal(size=(8, d)), rng.normal(size=8)), (rng.normal(size=(1, 8)), rng.normal(size=1))]
    score = ra.PhaseMLPScore(weights, np.zeros(d), np.ones(d))
    x, y = rng.normal(M.a, 0.2, (6, 50)), rng.normal(0, 0.1, (6, 50))
    t = np.broadcast_to(np.linspace(0, M.horizon, 50), (6, 50))
    v = score(x, y, t)
    assert v.shape == (6, 50)
    assert np.allclose(v.ravel(), score.logit_f(ra.gated_phase_features(x.ravel(), y.ravel(), t.ravel())))
    assert np.allclose(score(x[:, 7], y[:, 7], t[0, 7]), v[:, 7])            # scalar time, as in AMS
    again = pickle.loads(pickle.dumps(score))
    assert type(again).__module__ == "studies.rare_events.reweighting_ablation" and np.allclose(again(x, y, t), v)
    # the plain MLPScore is unchanged by the hdiag hook: calling it equals logit_f(features)
    d0 = sd.features(0.0, 0.0, 0.0).shape[1]
    plain = sd.MLPScore([(w[:, :d0], b) if i == 0 else (w, b) for i, (w, b) in enumerate(weights)],
                        np.zeros(d0), np.ones(d0))
    assert np.array_equal(plain(x[0], y[0], t[0]), plain.logit_f(sd.features(x[0], y[0], t[0])))


def test_task_counts_and_order():
    assert (ra.R1_POOR, ra.R1_OTHER, ra.R1_SEEDS) == (cluster_reweighting.POOR_SEEDS, cluster_reweighting.OTHER_SEEDS, cluster_reweighting.SEEDS)
    assert (ra.REPS, ra.BLOCK, ra.N, ra.KILL) == (50, 10, 200, 0.05)
    tr = ra.tasks("switch-train")
    assert len(tr) == 16 and len({(t["arm"], t["seed"]) for t in tr}) == 16
    assert {t["seed"] for t in tr[:12]} == set(ra.R1_POOR) and {t["seed"] for t in tr[12:]} == {15, 16}
    ev = ra.tasks("switch-eval")
    names = ra.r1_score_names()
    assert len(names) == 41 == len(set(names)) and len(ev) == 205
    assert names[:25] == cluster_reweighting.score_names()                       # exact, plain, site- and cluster-reweighted
    assert {t["score"] for t in ev[185:]} == {f"abl:{a}:{s}" for a in ra.ABLATION_ARMS for s in (15, 16)}
    assert sorted(r for t in ev if t["score"] == "abl:feat:10" for r in t["reps"]) == list(range(50))
    assert len(ra.tasks("gated-train")) == 6 and len(ra.tasks("gated-eval")) == 65
    assert ra.gated_score_names() == ["oracle"] + [f"{a}-{s}" for a in ("plain", "kbal", "phase", "feat")
                                                 for s in (0, 1, 2)]
    assert len(ra.tasks("switch-diag")) == len(ra.tasks("gated-diag")) == 1
    with pytest.raises(ValueError):
        ra.tasks("train")
    assert ra.system_of("switch-eval") == "switch" and ra.system_of("gated") == "gated"


def test_ablation_models_never_take_another_models_name():
    base_r1 = {"self", "balanced", "kbal", "fixed", "fresh", "freshbal"}
    assert not set(ra.ABLATION_ARMS) & base_r1 and not set(ra.ABLATION_ARMS) & {*sd.ARMS, "orc"}
    abl_r1 = {ra.r1_model_path(a, s, r).name for a in ra.ABLATION_ARMS for s in ra.R1_SEEDS for r in range(4)}
    other_r1 = {f"abl-{a}-{s}-r{r}.pkl" for a in base_r1 for s in range(20) for r in range(4)}
    assert len(abl_r1) == 64 and not abl_r1 & other_r1
    other_gated = {f"{m}-r{r}.pkl" for m in sd.MODELS for r in range(4)}
    abl_gated = {f"{a}-{s}-r{r}.pkl" for a in ra.ABLATION_ARMS for s in ra.GATED_SEEDS for r in range(4)}
    assert not abl_gated & other_gated
    # the training entry points refuse the other training variants outright
    for arm in ("self", "plain", "kbal", "balanced"):
        with pytest.raises(ValueError):
            ra.r1_train(None, None, arm, 10)
        with pytest.raises(ValueError):
            ra.gated_train(arm, 0)
