"""Shared test setup."""
import os
import tempfile

import pytest

# Keep caches and outputs written by the experiment modules out of the repository.
os.environ.setdefault("RARE_EVENTS_OUT", tempfile.mkdtemp(prefix="rare_events_test_"))


@pytest.fixture(autouse=True)
def _restore_torch_default_dtype():
    """Some training code sets float64 as torch's global default. Restore the default after each test."""
    try:
        import torch
    except ImportError:
        yield
        return
    dtype = torch.get_default_dtype()
    yield
    torch.set_default_dtype(dtype)
