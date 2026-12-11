"""Shared settings and helpers for the switch experiments.

``OUT`` is the output root (environment variable ``RARE_EVENTS_OUT``, default ``output``), ``_rng`` derives an
independent random stream from a key, ``TOGGLE`` holds the harvest and training sizes of the learned guides, and
``_r1_guide`` is the tuned time-dependent hand-built guide of the switch (read from the headroom experiment's
``winners.json``, see ``headroom``). Imported by the switch, antibiotic-system and label-free modules.
This module has no command line.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from stochsim.streams import derive_seed

from .scores import TimeLinearScore

OUT = Path(os.environ.get("RARE_EVENTS_OUT", "output"))
ROOT_SEED = 20261121

# Fixed stream keys used for the saved results. Every random stream is derived from one of these strings together
# with the task's own identifiers, so changing a key changes the random numbers of that experiment.
SEED_KEYS = {
    "switch": "pilot",
    "headroom": "h0",
    "diffusion_core": "s0",
    "diffusion_initial_levels": "pilot",
    "gated_diffusion": "icml-s0d",
    "four_well_learned": "icml-s0b",
    "gated_learned_prefix": "icml-s0d-learned-",
    "rare_region_edit": "icml-e1c",
    "cluster_reweighting": "icml-e5",
    "reweighting_ablation": "icml-e6",
    "switch_plain_train": "toggle-self-train",
    "switch_hand_train": "toggle-train",
    "switch_exact_harvest_train": "toggle-cov-train",
    "switch_guide_levels": "toggle-h1-levels",
    "switch_guide_diag": "toggle-h1",
    "switch_hand_eval": "toggle",
    "switch_learned_eval": "toggle-followup",
    "switch_guide_ams": "h1ams",
    "switch_over_rating": "advcmp",
    "switch_reweight_eval": "abl",
    "switch_plain_eval": "self",
    "switch_capped_network": "cap:toggle_followup/models/regress_oh-1",
    "antibiotic_residual_train": "pinn-train",
    "antibiotic_residual_eval": "labels",
    "switch_residual": "lf-pinn2",
    "switch_residual_train": "lf-pinn2-train",
    "switch_residual_diag": "lf-pinn2-diagharvest",
    "switch_bellman": "lf-tdr1",
    "switch_bellman_train": "lf-tdr1-train",
    "ito_residual": "icml-pa",
    "ito_residual_harvest": "pa-harvest",
    "ito_residual_keep": "pa-keep",
    "ito_residual_check": "pa-check",
    "ito_residual_check_keep": "pa-check-keep",
    "ito_restarts": "lf-anchor",
    "ito_short": "lf-itoshort",
    "bellman_targets": "lf-btd",
    "control_learning": "lf-doob",
    "control_learning_main": "lf-doob-confirm",
    "control_learning_cross_entropy": "lf-doob-ce-confirm",
    "time_offset": "lf-trce-calib",
    "trust_region_train": "lf-trce",
    "trust_region_first": "lf-trce-pilot",
    "trust_region_main": "lf-trce-confirm",
    "polishing_train": "lf-trce-s2-train",
    "polishing_first": "lf-trce-s2",
    "polishing_main": "lf-trce-s2-confirm",
    "polishing_calib": "lf-trce-s2-cal",
    "control_learning_offset": "lf-trce-lv2c",
    "highdim_core": "lf-hdgate",
    "gated16d": "lf-hdgate2",
    "gated16d_candidates": "pilot",
    "gated16d_control_learning": "lf-hdgate2-lv2",
    "gated16d_learned_first": "learn-eval",
    "gated16d_learned_main": "learn-confirm",
    "chain16": "lf-acchain",
    "chain16_candidates": "pilot",
    "chain16_hand_eval": "eval-v1",
    "chain16_control_learning": "lf-acchain-lv2",
    "chain16_learned_first": "learn-eval",
    "chain16_learned_main": "learn-confirm",
    "chain16_hand_fit": "hand2-fit",
    "importance_sampling": "lf-is-arm",
    "importance_sampling_eval": "is-v1",
    "importance_sampling_chain": "acchain",
    "importance_sampling_gated_prefix": "s0d-",
    "chain_reduced_raw": "lf-e2-raw",
    "chain_reduced_tm": "lf-e2-tm",
    "chain_reduced_tmd": "lf-e2-tmd",
    "chain_reduced_table_fit": "e2-table-fit",
    "chain_reduced_msm_fit": "e2-msm-fit",
    "chain_workload": "lf-e3-amortize",
    "chain_workload_eval": "e3-v1",
    "chain_workload_calib": "e3-calib",
    "chain_workload_scan": "e3-scan",
    "chain_workload_ref": "e3-ref",
    "chain_baselines": "lf-e8",
    "chain_baselines_eval": "e8-v1",
    "chain_baselines_fit": "e8-fit",
    "chain_baselines_validation": "e8-val",
    "chain_baselines_calib": "e8-calib",
}

# Harvest runs and fit steps used to train the first learned guides of the switch.
TOGGLE = {"runs": 20, "steps": 3000}


def _rng(*key) -> np.random.Generator:
    return np.random.default_rng(derive_seed(ROOT_SEED, SEED_KEYS["switch"], *key))


def _r1_guide(problem):
    """The tuned time-dependent hand-built guide of the switch, c*t + log(w.x)."""
    from . import headroom
    w, rate = json.loads((headroom.OUT/"winners.json").read_text())["r1"]["timed"]
    return TimeLinearScore(problem.network, w, rate)
