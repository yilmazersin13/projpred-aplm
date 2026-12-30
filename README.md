# ProjPred-APLM: Hierarchical Projection Predictive Inference for High-Dimensional Additive Partial Linear Models

Reproducible code and numerical results for the SORT manuscript *"Hierarchical Projection Predictive Inference for High-Dimensional Additive Partial Linear Models"* (Ersin Yilmaz, Department of Statistics, Mugla Sitki Kocman University).

## Files

- `projpred_aplm_sim.py`: Runs the 500-replication simulation study (S1 to S5), the three-way reference-model ablation, the 100-replication sensitivity study on `(M, w)`, and regenerates `fig_sim_path_journal.pdf` and `fig_sim_recovery_journal.pdf`.
- `projpred_aplm_real.py`: Runs the 10-split real data benchmarks on Riboflavin and Tecator NIR (with inner-fold covariate selection for all competitors and full proximal gradient residual checks) and regenerates `fig_real_paths_journal.pdf`.
- `sim_results_journal_v4.json`: Saved 500-replication simulation, ablation, sensitivity, MCMC, and KKT results.
- `real_results_journal_v5.json`: Saved 10-split real data, ablation, full-fit, MCMC, and KKT results.

## Requirements

Python 3.10+ with `numpy`, `scipy`, `scikit-learn`, `joblib`, and `matplotlib`.

## Usage

```bash
# Run full 500-replication simulation study (parallel across 7 CPU cores)
python3 projpred_aplm_sim.py --n-reps 500 --sens-reps 100 --n-jobs 7 --out sim_results_journal_v4.json

# Run 10-split real data benchmarks (Riboflavin + Tecator NIR)
python3 projpred_aplm_real.py --n-splits 10 --out real_results_journal_v5.json
```
