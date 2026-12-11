# Evaluation protocol for Experiments A–C

## Split use

- Train generative models and independent evaluators using only `train` rows marked `keep`.
- Select checkpoints and thresholds on `validation` only.
- Keep `test` images out of training, prompt/template tuning, and checkpoint selection. Use them once the protocol is fixed for final evaluation.
- No patient/slide IDs are available in the current dataset record. Report this limitation; do not call the split patient-independent.

## Matched class-only and morphology comparisons

Experiments A and B must use the same architecture, base weights, image resolution, preprocessing, split manifest, training budget, sample count, and seed schedule. A uses the cell class condition. B adds the selected literal morphology value. Record any difference that cannot be matched.

## Measures

- **Target attribute control:** independent attribute evaluator accuracy, precision/recall/F1 by attribute value, and confusion matrix; report evaluator performance on real held-out test images first.
- **Class fidelity:** independent class evaluator on generated samples, with its test performance and limitations.
- **Image quality and diversity:** FID/KID with feature extractor, dimensions, input preprocessing, sample count, and random seeds; visual grid review and near-duplicate analysis. FID alone is not evidence of attribute control or biological plausibility.
- **Non-target stability:** in Experiment C, compare other evaluated attributes while changing one target condition. Interpret changes alongside empirical training-set co-occurrence, rather than requiring every correlated attribute to stay fixed.
- **Biological/structural plausibility:** assess frequent attribute combinations against real training/validation distributions; consider mask/region checks and expert review where available.

## Test isolation and artifact record

For each run, save the config, code revision and dirty state, dataset-manifest hash, model and weight source/license, random seeds, training log, checkpoint reference, prompt-manifest checksum, generated sample metadata, evaluator version, and evaluation output. Keep generated images out of the real test set. Run nearest-neighbor checks against training images to identify memorization.
