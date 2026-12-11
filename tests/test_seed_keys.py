"""The stream keys of the saved results must not change: a changed key changes every random number derived from it."""
import hashlib
import json

from studies.rare_events.common import SEED_KEYS


def test_seed_keys_unchanged():
    digest = hashlib.sha256(json.dumps(SEED_KEYS, sort_keys=True).encode()).hexdigest()
    assert digest == "6a52de122a2273a716e680f1171cd44dc849c5dade921c4c8fced37a18ee7787"
