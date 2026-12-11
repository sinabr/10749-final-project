"""Seed derivation."""
import pytest

from stochsim.streams import derive_seed


def test_derived_seeds_are_deterministic_and_distinct():
    assert derive_seed(3, "faults") == derive_seed(3, "faults")
    assert len({derive_seed(3, "faults"), derive_seed(4, "faults"), derive_seed(3, "setup"),
                derive_seed(3, "fault", "a"), derive_seed(3, "fault", "b")}) == 5
    for bad in (True, "3", 3.0, None):
        with pytest.raises(TypeError):
            derive_seed(bad)


def test_known_value_is_stable():
    # Changing the construction would silently change every experiment's random numbers.
    assert derive_seed(1, "a") == int.from_bytes(__import__("hashlib").sha256(b"1:a").digest()[:8], "big")
