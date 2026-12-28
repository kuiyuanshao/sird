# SIRD

Sample Imputation via Conditional Residual Denoising Diffusion Networks for regression inference under two-phase sampling.
This repository contains the method, simulation studies, a clinical case study,
ablation experiments and selected results for the SIRD paper.

## Layout

| Directory | Contents |
| --- | --- |
| `src/sird/` | Python implementation and hyperparameter tuner. |
| `experiments/nutrition/` | Nutrition simulations with Gaussian and binomial analysis models. |
| `experiments/survival/` | Cox model simulations with covariate error and combined outcome/covariate error. |
| `experiments/vccc/` | Vanderbilt Comprehensive Care Clinic case study. |
| `experiments/ablation/` | SIRD architecture, loss and imputation-uncertainty experiments. |
| `experiments/val50_interaction/` | 50%-validation interaction sensitivity study for nutrition and survival. |
| `experiments/runtime_benchmark/` | Controlled single-workstation CPU and CUDA runtime benchmarks. |
| `benchmarks/` | GAIN and TabCSDI implementations. |
| `R/` | Shared estimation, evaluation, tuning and table helpers. |

## Experiments

The numbered scripts cover data preparation, validation sampling, imputation,
and result extraction. Each study has separate SIRD runners for bootstrap
(`03_run_simulation_sird_bootstrap.py`) and Laplace MI
(`03_run_simulation_sird_laplace.py`), with matching Slurm scripts.

Comparators include MICE-PMM, MICE-RF, mixgb, generalised raking, GAIN and TabCSDI,
with validated-data, unvalidated-data, complete-case and IPW analyses where implemented.
The nutrition study also retains its oracle runner.

Run `analysis.R` in a method folder under `comparisons_tuning/` to record how its settings
were chosen. It reads the saved search results and writes `*_selection.csv`, with one row
per parameter, and `*_candidates.csv`, with the trials behind the choice.
`experiments/ablation/analysis.R` writes the same files for the ablation searches.

## Installation

```bash
python -m pip install -e .
```

Each study provides an R package setup script. Run study scripts from their
study directory, ablations from `experiments/ablation`, and comparator tuning
scripts from their respective subdirectories. On NeSI, CPU Python Slurm scripts
default to `/nesi/nobackup/uoa04264/sird-laplace-venv`. Set `VIRTUAL_ENV_PATH`
to use another environment. The GPU tuning script requires `VIRTUAL_ENV_PATH`
to point to a CUDA-enabled Python environment.

From the Nutrition study directory, run `Rscript 04_retrieve_estimates.R
sird_laplace` to extract the available Laplace imputations. Rerunning the
command fills missing `Design` and `ID` pairs in the existing SBP and HTN
result files. Run `Rscript 05_generate_results.R` to refresh the summary.

## Results

Each study's `simulations/results/` directory contains selected result exports.
Source datasets and completed imputations are required to regenerate analyses.

## License

MIT. See `LICENSE`.
