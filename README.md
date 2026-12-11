# WBCDiffusion-v2

Research code and records for morphology-conditioned white blood cell image generation. The current project brief is [docs/WBCDiffusion_PROJECT_PLAN.md](docs/WBCDiffusion_PROJECT_PLAN.md).

## Current verified state

- WBCAtt+ was downloaded previously and remains at `/projects/_hdd/keyi005hdd/dinobloom/raw/wbcattplus/`; do not download it again.
- Its image/mask integrity audit, exact duplicate review, and frozen split manifest are in `docs/data/` and `data/splits/`.
- A prior unconditional DDPM on WBCAtt+ completed 200,000 updates; it is recorded only as historical context in `docs/experiment_log.md`.
- The next planned work is CytoDiff-style class-conditioned generation, then a matched morphology-conditioned pilot. No DDPM retraining is planned.

## First commands on the existing cluster environment

Run these from this repository on the cluster. They only process the already downloaded annotations and frozen manifest; they do not download images or start training.

```bash
python scripts/build_wbcattplus_attribute_manifest.py \
  --annotations /projects/_hdd/keyi005hdd/dinobloom/raw/wbcattplus/annotations/pbc_attr_v1_ccrop_all.csv \
  --split-manifest data/splits/wbcattplus-split-manifest.csv \
  --output-dir data/splits/attribute_audit
```

The generated `data/splits/attribute_audit/` directory contains the joined attribute manifest, class/attribute distributions, pairwise co-occurrences, and dataset summary. Review it and the official definitions before choosing the pilot attribute.

To write auditable class-only and class-plus-attribute condition strings for each retained sample:

```bash
python scripts/build_wbcattplus_prompts.py \
  --manifest data/splits/attribute_audit/wbcattplus_attribute_manifest.csv \
  --output-dir data/splits/prompt_manifests \
  --attributes cell_size --split train --class-filter Eosinophil
```

This writes prompt manifests only; it does not train a model. Model identity, licenses, resolution, and training settings remain unset in the CytoDiff config templates until reviewed.

The original data and checkpoints stay outside Git. See [the dataset audit handoff](docs/data/wbcattplus-audit-handoff.md), [evaluation protocol](docs/evaluation_protocol.md), and [next experiment plan](docs/next_experiment_plan.md) before scheduling any model job.
