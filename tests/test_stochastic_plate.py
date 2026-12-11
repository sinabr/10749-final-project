"""Tests of the plate assay, multi-well procedures and the structured reference."""
import itertools

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from scipy.stats import multinomial

from stochsim.science.stochastic import Ensemble, Read, SetCondition, forward, run
from stochsim.science.stochastic.plate import PlateAssay, _split_expectation, plate_conditions

# Fast, low-count rates so generic FSP over several vessels stays small.
TOY = {"on": 0.3, "off": 0.3, "transcription": 0.6, "mrna_decay": 0.5, "translation": 0.5,
       "protein_decay": 0.1}
CAPS = dict(mrna_cap=6, protein_cap=9)


def toy_plate(**overrides):
    settings = dict(read_times=(4.0, 5.0), incubation=3.0, threshold=4, templates=2, rates=TOY)
    settings.update(overrides)
    return PlateAssay(**settings)


def monte_carlo(assay, n, seed):
    ens = Ensemble.replicate(assay.initial_state(), n, volume=assay.initial_volume())
    stopped, hit, _ = run(assay.network, ens, assay.timeline(), np.random.default_rng(seed))
    assert not stopped.any()
    return hit.mean(), np.sqrt(hit.mean()*(1 - hit.mean())/n)


def test_conditions_and_timeline_structure():
    conditions = plate_conditions(TOY, room_factor=0.5)
    assert conditions["room"]["translation"] == 0.25
    assert conditions["quenched"]["transcription"] == 0 and conditions["quenched"]["mrna_decay"] == 0.5
    assert set(conditions["frozen"].values()) == {0.0}
    assay = toy_plate(read_times=(6.0, 4.0, 5.0), template_mean=1.5, templates=0)
    timeline = assay.timeline()
    kinds = [type(e.operation).__name__ for e in timeline.events]
    assert kinds[:3] == ["Add", "Aliquot", "SetCondition"]
    reads = [e for e in timeline.events if isinstance(e.operation, Read)]
    assert [e.time for e in reads] == [4.0, 5.0, 6.0]
    assert [e.operation.vessel for e in reads] == [2, 3, 1]  # well w lives in vessel w + 1
    assert timeline.horizon == 6.0
    switches = [e for e in timeline.events if isinstance(e.operation, SetCondition) and e.time == 3.0]
    assert sorted(e.operation.vessel for e in switches) == [1, 2, 3]
    assert assay.initial_volume() == [1.0, 0.0, 0.0, 0.0]


def test_invalid_plates_are_rejected():
    with pytest.raises(ValueError, match="after incubation"):
        toy_plate(read_times=(2.0,))
    with pytest.raises(ValueError, match="not both"):
        toy_plate(template_mean=1.0)
    with pytest.raises(ValueError, match="positive fixed template"):
        toy_plate(templates=0)
    with pytest.raises(ValueError, match="fill"):
        toy_plate(fill=(0.6, 0.6))
    with pytest.raises(ValueError, match="after_incubation"):
        toy_plate(after_incubation="fridge")


def test_split_expectation_matches_brute_force_multinomial():
    rng = np.random.default_rng(3)
    n, fill = 4, (0.2, 0.35, 0.3)
    survive = [rng.random(n + 1) for _ in fill]
    brute = 0.0
    for counts in itertools.product(range(n + 1), repeat=len(fill)):
        if sum(counts) > n:
            continue
        p = multinomial.pmf(list(counts) + [n - sum(counts)], n, list(fill) + [1 - sum(fill)])
        brute += p*np.prod([s[c] for s, c in zip(survive, counts)])
    assert _split_expectation(n, fill, survive) == pytest.approx(brute, rel=1e-12)


def test_shared_solve_matches_per_well_backward_solves():
    assay = toy_plate(read_times=(5.0, 4.0, 4.0), fill=(0.3, 0.3, 0.3))
    fast_low, fast_high = assay.all_well_failures(max_templates=2, **CAPS)
    for w in range(assay.wells):
        low, high = assay.well_failure(w, max_templates=2, **CAPS)
        assert fast_low[w] == pytest.approx(low, abs=1e-13)
        assert fast_high[w] == pytest.approx(high, abs=1e-13)
        assert np.all(low <= high + 1e-15)


@pytest.mark.parametrize("after", ["room", "quenched"])
def test_structured_reference_equals_generic_fsp_on_two_wells(after):
    assay = toy_plate(after_incubation=after)
    structured = assay.reference(max_templates=2, **CAPS)
    space = assay.generic_space(max_templates=2, **CAPS)
    generic = forward(space, assay.timeline(), assay.initial_state(), condition="incubate",
                      volume=assay.initial_volume())
    # Both are certified intervals for the same probability. They must overlap and be tight.
    g_low, g_high = generic["probability"], generic["probability"] + generic["overflow"]
    assert structured["probability"] <= g_high + 1e-12 and g_low <= structured["upper"] + 1e-12
    assert abs(structured["probability"] - g_low) < 1e-5
    assert structured["gap"] < 5e-4 and generic["overflow"] < 5e-4


@pytest.mark.parametrize("settings", [
    dict(read_times=(4.0, 4.5, 5.0, 6.0), template_mean=2.0, templates=0, fill=(0.2,)*4),
    dict(read_times=(4.0, 5.0, 6.0), templates=3, threshold=1, above=False, fill=(0.3,)*3),
], ids=["poisson-loading-4-wells", "dropout-3-wells"])
def test_structured_reference_agrees_with_monte_carlo_beyond_generic_reach(settings):
    assay = toy_plate(**settings)
    ref = assay.reference(max_templates=8, mrna_cap=10, protein_cap=16)
    assert ref["gap"] < 1e-3
    estimate, se = monte_carlo(assay, 60000, seed=11)
    assert ref["probability"] - 4*se <= estimate <= ref["upper"] + 4*se


def test_generic_fsp_is_infeasible_at_realistic_plate_scale():
    assay = PlateAssay(read_times=tuple(20.0 + w for w in range(8)), incubation=20.0, threshold=40,
                       template_mean=4.0, fill=(0.125,)*8)
    with pytest.raises(ValueError, match="infeasible"):
        assay.generic_space(max_templates=6, mrna_cap=40, protein_cap=100)
