"""Reaction networks used by the course project.

Rates are synthetic and in arbitrary model time units. They are not fitted to a
real assay. ``DEFAULT_RATES`` are the default values.
"""
from __future__ import annotations

from typing import Mapping, Optional

from .network import Network, Reaction

DEFAULT_RATES = {"on": 0.05, "off": 0.1, "transcription": 1.0,
                "mrna_decay": 0.2, "translation": 0.5, "protein_decay": 0.05}

TELEGRAPH_SPECIES = ("G_off", "G_on", "M", "P")


def telegraph(conditions: Optional[Mapping[str, Mapping[str, float]]] = None) -> Network:
    """Two-state (telegraph) gene expression with explicit template states.

    Each DNA template switches between off and on. On templates transcribe
    mRNA, mRNA is translated to protein, and both decay. G_off and G_on are
    species, so the template count is conserved and aliquoting splits
    templates between wells like any other molecule.
    """
    return Network(
        species=TELEGRAPH_SPECIES,
        reactions=(
            Reaction("switch_on", {"G_off": 1}, {"G_on": 1}, "on"),
            Reaction("switch_off", {"G_on": 1}, {"G_off": 1}, "off"),
            Reaction("transcription", {"G_on": 1}, {"G_on": 1, "M": 1}, "transcription"),
            Reaction("mrna_decay", {"M": 1}, {}, "mrna_decay"),
            Reaction("translation", {"M": 1}, {"M": 1, "P": 1}, "translation"),
            Reaction("protein_decay", {"P": 1}, {}, "protein_decay"),
        ),
        conditions=dict(conditions) if conditions is not None else {"incubate": DEFAULT_RATES},
    )
