"""Seeds derived from one root seed and a key.

Every repetition, training seed and evaluation call in the experiments draws from its own generator, seeded by
``derive_seed(root, *key)``. Adding or removing a task therefore never shifts the random numbers of another task.
"""
from __future__ import annotations

import hashlib


def derive_seed(root: int, *key: object) -> int:
    """A 64-bit seed determined by ``root`` and ``key``. Distinct keys give unrelated seeds."""
    if isinstance(root, bool) or not isinstance(root, int):
        raise TypeError("root seed must be an integer")
    text = ":".join([str(root), *(str(part) for part in key)])
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
