"""Tests that the estimators are unbiased against exact references and count their cost correctly."""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from stochsim.science.stochastic import (Event, Network, Reaction, Read, SetCondition, StateSpace, Timeline,
                                        backward, forward, telegraph)
from stochsim.science.stochastic.plate import PlateAssay, plate_conditions
from studies.rare_events.estimators import Problem, ams, fixed_splitting, monte_carlo
from studies.rare_events.scores import CommittorScore, ProteinScore

NET = telegraph(plate_conditions())
P = NET.species_index("P")


def one_template(s):
    return s[:, 0, 0] + s[:, 0, 1] == 1


def unbiased(estimator, truth, repetitions, seed):
    values = np.array([estimator(np.random.default_rng(seed + i)).value for i in range(repetitions)])
    se = values.std(ddof=1)/np.sqrt(repetitions)
    assert se > 0, "every repetition returned the same value"
    assert abs(values.mean() - truth) < 4*se, (values.mean(), truth, se)
    return values


def first_passage(b=40):
    space = StateSpace(NET, [1, 1, 30, b], valid=one_template, absorbing=lambda s: s[:, 0, P] >= b)
    timeline = Timeline((), 20.0)
    truth = forward(space, timeline, [[1, 0, 0, 0]], condition="incubate")["probability"]
    problem = Problem(NET, timeline, np.array([[1, 0, 0, 0]]), condition="incubate",
                      target=lambda e, i: e.x[i, 0, P] >= b)
    return problem, truth, CommittorScore(backward(space, timeline, condition="incubate"), points=21)


def at_read(b=35):
    """Incubate, wait at room temperature, then a QC read at the horizon (protein >= b)."""
    timeline = Timeline((Event(15.0, SetCondition(0, "room")), Event(22.0, Read(0, "P", threshold=b))), 22.0)
    space = StateSpace(NET, [1, 1, 30, b + 40], valid=one_template)
    fwd = forward(space, timeline, [[1, 0, 0, 0]], condition="incubate")
    assert fwd["overflow"] < 1e-6  # negligible next to p ~ 1e-3
    problem = Problem(NET, timeline, np.array([[1, 0, 0, 0]]), condition="incubate")
    return problem, fwd["probability"], CommittorScore(backward(space, timeline, condition="incubate"), points=21)


def test_monte_carlo_counts_every_reaction():
    birth = Network(("X", "Y"), (Reaction("make", {"X": 1}, {"X": 1, "Y": 1}, "k"),), {"on": {"k": 2.0}})
    problem = Problem(birth, Timeline((), 3.0), np.array([[1, 0]]), condition="on")
    rng = np.random.default_rng(1)
    estimate = monte_carlo(problem, 500, rng)
    # Each reaction makes exactly one Y, so the cost counter must equal the total Y made.
    ens = problem.ensemble(500)
    from stochsim.science.stochastic import run
    _, _, reactions = run(birth, ens, problem.timeline, np.random.default_rng(1))
    assert estimate.reactions == reactions == int(ens.x[:, 0, 1].sum())
    assert estimate.seconds > 0 and estimate.value == 0.0


@pytest.mark.parametrize("method", ["monte_carlo", "fixed_protein", "ams_protein", "ams_committor"])
def test_first_passage_estimators_are_unbiased(method):
    problem, truth, committor = first_passage()
    estimator = {
        "monte_carlo": lambda r: monte_carlo(problem, 2048, r),
        "fixed_protein": lambda r: fixed_splitting(problem, 200, ProteinScore(40), [0.25, 0.5, 0.75], r),
        "ams_protein": lambda r: ams(problem, 60, ProteinScore(40), r, kill=0.2),
        "ams_committor": lambda r: ams(problem, 60, committor, r, kill=0.2),
    }[method]
    unbiased(estimator, truth, repetitions=30, seed=500)


@pytest.mark.parametrize("method", ["fixed_committor", "ams_committor", "ams_protein"])
def test_at_read_estimators_are_unbiased(method):
    problem, truth, committor = at_read()
    assert 1e-4 < truth < 1e-2
    estimator = {
        "fixed_committor": lambda r: fixed_splitting(problem, 200, committor, [0.02, 0.1, 0.4], r),
        "ams_committor": lambda r: ams(problem, 60, committor, r, kill=0.2),
        "ams_protein": lambda r: ams(problem, 60, ProteinScore(35), r, kill=0.2),
    }[method]
    unbiased(estimator, truth, repetitions=30, seed=900)


def test_estimators_are_unbiased_on_a_two_well_plate():
    toy = {"on": 0.3, "off": 0.3, "transcription": 0.6, "mrna_decay": 0.5, "translation": 0.5,
           "protein_decay": 0.1}
    assay = PlateAssay(read_times=(4.0, 5.0), incubation=3.0, threshold=6, templates=2, rates=toy)
    space = assay.generic_space(max_templates=2, mrna_cap=8, protein_cap=12)
    fwd = forward(space, assay.timeline(), assay.initial_state(), condition="incubate",
                  volume=assay.initial_volume())
    truth = fwd["probability"]
    assert fwd["overflow"] < 1e-2*truth  # truncation far below Monte Carlo error
    committor = CommittorScore(backward(space, assay.timeline(), condition="incubate",
                                        volume=assay.initial_volume()), points=5)
    problem = Problem(assay.network, assay.timeline(), assay.initial_state(), condition="incubate",
                      volume=assay.initial_volume())
    unbiased(lambda r: monte_carlo(problem, 4000, r), truth, repetitions=20, seed=40)
    unbiased(lambda r: ams(problem, 60, committor, r, kill=0.2), truth, repetitions=20, seed=70)
    unbiased(lambda r: ams(problem, 60, ProteinScore(6, vessels=(1, 2)), r, kill=0.2), truth,
             repetitions=20, seed=90)


def test_committor_guided_splitting_beats_protein_splitting_per_reaction_at_rare_thresholds():
    problem, truth, committor = first_passage(b=55)
    def work_normalized(estimator, seed):
        estimates = [estimator(np.random.default_rng(seed + i)) for i in range(20)]
        values = np.array([e.value for e in estimates])
        relative_variance = np.mean((values - truth)**2)/truth**2
        return relative_variance*np.mean([e.reactions for e in estimates])
    oracle = work_normalized(lambda r: ams(problem, 60, committor, r, kill=0.2), 10)
    protein = work_normalized(lambda r: ams(problem, 60, ProteinScore(55), r, kill=0.2), 10)
    assert oracle < protein


def test_estimator_edge_cases():
    problem, _, committor = first_passage()
    with pytest.raises(ValueError):
        fixed_splitting(problem, 10, committor, [0.5, 0.4], np.random.default_rng(0))
    with pytest.raises(ValueError):
        ams(problem, 10, committor, np.random.default_rng(0), kill=1.0)
    # An unreachable target: every path ties at the same maximum and AMS reports zero.
    impossible = Problem(NET, Timeline((), 0.5), np.array([[1, 0, 0, 0]]), condition="frozen",
                         target=lambda e, i: e.x[i, 0, P] >= 1)
    estimate = ams(impossible, 20, ProteinScore(1), np.random.default_rng(0))
    assert estimate.value == 0.0 and "extinct_at" in estimate.diagnostics
