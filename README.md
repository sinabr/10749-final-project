# Learned committor guides for rare-event splitting

Code and saved results for a course project (10-749) on learning the guide function ("reaction coordinate") of
adaptive multilevel splitting (AMS), an estimator of rare failure probabilities p in stochastic simulations.

AMS runs a population of simulated paths, repeatedly removes the paths with the lowest guide value and copies the
others. Its variance depends on how well the guide orders states by their committor q, the probability of failing
from a given state. The project uses small systems where q can be computed exactly (finite state projection,
a branching formula, or a backward recursion), so every learned guide can be compared with the exact one:

- a genetic switch and an antibiotic persister system (continuous-time Markov chains, p from 1e-6 to 1e-9)
- a gated diffusion, where failure needs an unlikely climb inside a short time window
- a 16-dimensional gated diffusion and a 16-site stochastic Allen-Cahn chain

The experiments measure how much a better guide can save, how guide errors turn into variance, why networks that
fit q well can still give poor AMS estimates, how loss reweighting repairs this, how label-free training methods
behave (residual losses, Bellman targets, control learning and polishing), and what training costs.

## Repository structure

```
src/stochsim/                 stochastic simulation core
  streams.py                  derive_seed: one independent random stream per task and repetition
  science/stochastic/         reaction networks, Gillespie simulation, timelines, FSP, branching references, models
studies/rare_events/          experiments, estimators and figure code
  estimators.py, scores.py    AMS, fixed-level splitting, plain Monte Carlo, hand-built and exact guides
  learned_scores.py           networks, features and training for learned guides
  common.py                   output root, seeds and shared switch helpers
  headroom.py ... chain_cost_report.py   one module per experiment (see the tables below)
  cost_sweep/                 break-even analysis of the chain cost comparison
  report_figures.py           the five report figures, from results/
  report_numbers.py           the main numbers quoted in the text, from results/
  run_array.sbatch            generic Slurm array script
results/                      saved summaries read by the figure and number scripts
  switch/  gated_diffusion/  gated_diffusion_16d/  chain_16site/  mueller_brown/
tests/                        pytest suite
```

## Setup

Python 3.11 or newer (tested with 3.12). From the repository root:

```
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
pytest -q
```

The full test suite takes about 6 minutes on one laptop core. Dependencies: numpy, scipy, torch (CPU), matplotlib.

## Reproducing the report

All figures and numbers in the report are computed from the JSON files in `results/`. No simulation is needed:

```
python studies/rare_events/report_figures.py figures     # writes the five figures to figures/
python studies/rare_events/report_numbers.py             # prints the main numbers, labeled by section
```

| Report item | Data in `results/` | Produced by (`python -m studies.rare_events.<module>`) |
|---|---|---|
| Fig. 1, Sec. 4.1 | `switch/headroom.json` | `headroom analyze` |
| Fig. 2, Sec. 4.2 | `switch/guide_errors.json` | `switch_learned analyze guide-report` |
| Fig. 3 left, Sec. 4.3 | `switch/rare_region_edit.json` | `rare_region_edit analyze` |
| Fig. 3 right, Sec. 4.3 | `switch/cluster_reweighting_{diag,eval}.json` | `cluster_reweighting analyze eval`, `cluster_reweighting run diag 0` |
| Fig. 4, Sec. 4.3 | `gated_diffusion/overlap_{base,preload}.json`, `gated_diffusion/reweighting_ablation_*.json` | `gated_diffusion_learned summary-heldout`, `reweighting_ablation summary gated` |
| Table 1, Sec. 4.4 | `switch/reweighting_ablation.json`, `gated_diffusion/reweighting_ablation_*.json` | `reweighting_ablation summary switch`, `reweighting_ablation summary gated` (once per `GATED_VARIANT`) |
| Fig. 5, Sec. 4.5 | `gated_diffusion/label_free/*.json` | `ito_residual summary`, `ito_residual_restarts summary`, `ito_residual_short summary`, `bellman_targets report`, `control_learning report`, `control_learning report-ce`, `polishing summary --group main` (reads the rows of `control_learning_offset` for its paired comparison) |
| Sec. 4.5, switch | `switch/label_free_{residual,bellman}.json` | `switch_residual report`, `switch_bellman report` |
| Sec. 4.5, Mueller-Brown | `mueller_brown/*.json` | `mueller_brown_check report` |
| Sec. 4.5, 16-D systems | `gated_diffusion_16d/*.json`, `chain_16site/{reference,learned}.json` | `gated16d_eval report`, `gated16d_learned_eval report`, `chain16_eval report`, `chain16_learned_eval report` |
| Sec. 4.6, switch | `switch/cost.json` | `switch_cost` |
| Sec. 4.6, chain | `chain_16site/cost_vs_weighted_ensemble.json`, `cost_break_even.json` | `chain_cost_report report CALIB.json`, then `cost_sweep.draws`, `cost_sweep.reuse_draws` and `cost_sweep.analyze` |

`CALIB.json` is a timing file written by `chain_cost_baselines calib OUT_DIR` on a single machine, after the AMS and
fitting runs. The same file is passed to `chain_cost_report select-validation CALIB.json` before the validation runs
(`chain_cost_baselines val TASK`).

Each JSON file in `results/` is a copy of the summary written by the module in the last column. The module
docstrings name the output file. A few numbers are not in a saved summary and are recomputed by rerunning their
stages:

- the Spearman correlations of the first networks and their mean estimate (Section 4.3, `hand` stage of `switch_learned`)
- the share within 2x of p (0 to 24%) of the switch networks site-reweighted on states from the hand-built guide
  (Section 4.4, `freshbal` in the `reweight-more` stage of `switch_learned`)
- the antibiotic-system residual result (Section 4.5, `antibiotic_residual`)

The two direct solve times of the switch (Section 4.6) were measured once and are entered as constants in
`switch_cost.py`.

Several switch stages read the states visited by AMS with the exact and with the hand-built guide. Copies are in
`results/switch/states/`. Before running those stages, copy them to `$RARE_EVENTS_OUT/switch_states/`.

## Rerunning the experiments

Every experiment module has the same command-line pattern, documented in its docstring:

```
python -m studies.rare_events.<module> tasks STAGE          # number of independent tasks in a stage
python -m studies.rare_events.<module> run STAGE INDEX      # one task (one block of AMS runs, one training seed, ...)
python -m studies.rare_events.<module> analyze [STAGE]      # summarize the rows written by the tasks
```

A few modules use named commands instead of `tasks`/`run`, for example `polishing train-slice|eval|summary` or
`chain_cost_baselines run GROUP TASK NTASKS`. Their docstrings list them. Stages that train networks come before
the stages that evaluate them, and each docstring states which stage needs which.

Outputs go to the folder in the environment variable `RARE_EVENTS_OUT` (default `output/` in the current
directory). The headroom experiment uses `HEADROOM_OUT` (default `$RARE_EVENTS_OUT/headroom`). The gated-diffusion
modules read the variant from `GATED_VARIANT` (`base` or `preload`). Other environment variables (thread counts,
sizes, output subfolders) are listed in the docstrings of the modules that read them.

Each task writes JSON lines and draws its random numbers from a stream keyed by (experiment, stage, guide,
repetition). Tasks can therefore run in any order and on any machine, and a rerun of a task reproduces its rows
exactly on the same software stack. The stream keys are collected in `SEED_KEYS` in `studies/rare_events/common.py`.
They are part of the seeds and must not be changed (a test checks them).

Every task uses one CPU core. On a Slurm cluster, run a stage as a job array with the generic script:

```
export RARE_EVENTS_OUT=$PWD/output
mkdir -p logs                        # the Slurm script writes its logs here
run_stage () {   # submit every task of one stage of the headroom experiment and wait for it
  N=$(python -m studies.rare_events.headroom tasks "$1")
  sbatch --wait --array=0-$((N-1)) --export=ALL,MODULE=headroom,ARGS="run $1 TASK" studies/rare_events/run_array.sbatch
}
run_stage prepare
run_stage tune
python -m studies.rare_events.headroom select      # picks the tuned guides, writes winners.json
run_stage levels
run_stage main
run_stage diag
python -m studies.rare_events.headroom analyze
```

Each stage needs the outputs of the stages before it (here prepare, tune, select, levels, then main and diag).
`TASK` is replaced by the array index. Add the partition, account and time limit of your cluster on the
`sbatch` command line. The script sets the thread counts of numpy and torch to one.

Expected cost, measured on recent x86 cores (one core per task):

- switch and antibiotic system (`headroom`, `switch_learned`, `rare_region_edit`, `cluster_reweighting`,
  `reweighting_ablation`): one AMS run takes seconds to a minute, and one network trains in about an hour. Each
  stage is tens to a few hundred core-hours.
- gated diffusion (`gated_diffusion_learned`, `ito_residual`, `ito_residual_restarts`, `ito_residual_short`,
  `bellman_targets`, `control_learning`, `time_offset`): similar, with polishing at up to 1e8 simulation steps per seed.
- 16-dimensional systems (`gated16d*`, `chain16*`): one AMS run takes 20 seconds to 2 minutes, and training one
  guide takes a few core-hours. The chain reference (8e8 plain paths) is about 80 core-hours.
- chain cost comparison (`chain_cost_*`, `importance_sampling`, `cost_sweep`): the plain Monte Carlo reference runs
  (up to 2.4e9 paths) dominate, a few hundred core-hours in total.

The exact references (FSP solves, backward recursions) take seconds to minutes and are cached under the output root.

## Names in the saved results

The result files use short names for guides and training variants. `oracle` is the exact committor, and `hand`,
`linear` and `timed` are the hand-built guides. `self` (switch) and `plain` (gated diffusion) mean plain training.
`balanced`, `kbal` and `phase` are site, cluster and phase reweighting, and `feat` adds the phase as an input.
On the 16-site chain, `full` is the learned guide and `we1` is weighted-ensemble splitting. Other names are defined
in the module that writes them.

## License

MIT. See `LICENSE`.
