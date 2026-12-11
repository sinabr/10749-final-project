"""Tests for control learning plus time offset at the main scale (studies/rare_events/control_learning_offset.py)."""
from studies.rare_events import control_learning_offset as C


def test_blocks_cover_every_run_once():
    b = C.blocks()
    keys = [(t["variant"], t["score"], r) for t in b for r in t["reps"]]
    assert len(b) == 2*7*20 and len(keys) == len(set(keys)) == 2*7*200
    assert sum(t["score"] == "oracle" for t in b) == 40
