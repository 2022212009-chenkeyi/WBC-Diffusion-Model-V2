# Decisions and constraints

- Keep the existing WBCAtt+ download and authoritative archive in its current HDD location. Do not download a second copy or move the source data.
- This v2 work follows the supplied plan's data-audit and CytoDiff-style class/morphology preparation. Per the current project direction, do not extend the prior DDPM experiment or migrate its implementation into v2.
- Keep large checkpoints, generated arrays, and active logs outside Git; version code, small metadata, configs, and compact reports.
- Keep the previous unconditional DDPM run separate from the planned class-conditioned and morphology-conditioned baselines.
- Use the frozen, deduplicated manifest. Its exact file hash is recorded in `configs/data/wbcattplus.toml` and the data handoff.
- Patient/slide IDs were not available in the prior audit; avoid claiming patient-level split independence.
- The next pilot attribute must be selected from the generated train-split counts and co-occurrence table, after checking the official definitions and sample support.
- No morphology-control architecture or independent attribute evaluator is assumed to exist until implemented and validated.
- At each experiment checkpoint, report completed work and evidence, then wait for the researcher's approval before beginning the next experiment.
