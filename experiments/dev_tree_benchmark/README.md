# Development-only tree benchmark

Run from the Retentra root with Python 3.11. The experiment reads the development partition through the project loader, checks the M3 config and fold hashes, and compares every retrained baseline margin with its saved development OOF counterpart. All writes go into this experiment directory. A rerun replaces the experiment outputs, including wall-clock timings.

```powershell
$dep = Join-Path $env:TEMP 'retentra-dev-benchmark-lightgbm460'
py -3.11 -m pip install --no-deps --target $dep lightgbm==4.6.0
$env:PYTHONPATH = "src;$dep"
$env:PYTHONDONTWRITEBYTECODE = '1'
py -3.11 -B experiments/dev_tree_benchmark/benchmark.py
py -3.11 -B -m pytest -p no:cacheprovider -q experiments/dev_tree_benchmark/test_benchmark.py tests/test_features.py tests/test_preprocess.py tests/test_sampling.py
```

## Result

The highest pooled OOF ROC-AUC was 0.647225 (300-tree XGBoost); its paired improvement over M3 was 0.000800 (95% CI 0.000118 to 0.001437). The 300-tree LightGBM scored 0.647051 (difference 0.000626, CI -0.000150 to 0.001377). Neither reproduced 0.69. At assumed 1.8% prevalence the M3 baseline retained the highest capture at both requested risk-ranking depths. Both challengers had a larger apparent-training versus validation AUC gap. These comparisons concern development predictions only.

## Design

The primary reference recreates the historical M3 folds. For this reference alone, a stratified 15% inner validation subset sets the tree count (patience 50); a fresh fit then uses all 64,000 outer-training customers. A supplementary run uses the submission's fixed 157-tree configuration in every fold. Both challengers use 300 trees without early stopping. No additional hyperparameters were searched.

All models use the same 14 numerical M3 features, the same unweighted case-control training sample and fold-specific seeds. A fresh M3 tree preprocessor is fitted inside each training partition. Native missing values are preserved; no category encoding, imputation or scaling is needed for these inputs. LightGBM uses leaf-wise growth, up to 31 leaves and depth five, 80% row and feature subsampling, and deterministic CPU training. XGBoost uses its M3 histogram and depth-wise configuration. The packages implement their own histogram bins and missing-value splits. Full settings and versions appear in protocol.json.

## Reading the outputs

- comparison.csv reports equal-weight mean fold and pooled OOF AUCs, conditional 95% intervals, paired AUC differences, aggregate training wall time and training-to-validation AUC gaps. Timings include fold-local preprocessing, baseline inner fitting and outer refitting, and exclude outer scoring and bootstrap.
- folds.csv gives individual fold tree counts, seeds, training times and train/validation AUCs.
- metrics.csv includes sample-scale and three population scenarios. PR-AUC uses average precision. Population log loss and Brier evaluate native model probabilities after prior correction with matching class weights. These are scoring diagnostics; no new calibration mapping was learned. Capture is the share of churners reached at an exact population-weighted contact depth, using the model's risk ranking and fractional allocation at tied boundaries.
- oof.parquet contains raw margins, customer IDs, labels and folds for development only. Paired intervals share the same 1,000 within-class customer resamples across candidates. They condition on these fitted models and exclude variability from refitting on other training populations.
