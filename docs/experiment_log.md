# Experiment log

## Prior WBCAtt+ unconditional DDPM (historical context only)

- Run ID: `wbcattplus-256-baseline-v1`
- Status: completed, 200,000 / 200,000 updates (Slurm job 279008, 2026-11-09 UTC).
- Data: frozen manifest; train 6,158, validation 1,028, test 3,098 after deterministic exact duplicate exclusion.
- Method: unconditional RGB DDPM, 256 × 256, 1,000 diffusion steps, epsilon prediction, batch 2, Adam at 2e-4, 5,000 warmup steps, EMA 0.9999.
- Sampling: 2,000 EMA samples, seed 2026.
- Evaluation: generated-vs-held-out-test FID 160.7302 using TorchMetrics/torch-fidelity Inception-v3, 2048-dimensional features; real train-vs-test reference FID 2.6209.
- Interpretation: this run is an unconditional data-domain baseline only. Its FID is neither an attribute-control measure nor evidence of class-conditioned generation. The report records visible color cast/artifacts during training previews; inspect the archived sample artifacts before making quality claims.
- The canonical run artifacts remain in the prior project at `/projects/keyi005ssd/WBCDiffusion/`; they were not migrated into this v2 workspace. This result is recorded as prior work only and will not be extended here.

## Status of planned Experiments A–C

- Experiment A (class-conditioned generation): not demonstrated by the unconditional DDPM run. The old code contains a reusable DDPM trainer but its WBC configuration did not feed class labels to the model.
- Experiment B (class plus morphology): not implemented. The attribute CSV and join/count script now make the labels available for pilot selection, but no CytoDiff/Stable Diffusion LoRA training implementation or independent attribute evaluator is in this repository yet.
- Experiment C (single-attribute manipulation): blocked on a validated Experiment B model and independent attribute evaluation.

Do not describe the historical unconditional run as completion of A, B, or C. The v2 experimental plan does not include further DDPM training.
