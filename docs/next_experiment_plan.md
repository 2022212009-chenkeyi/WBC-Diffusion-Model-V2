# Next experiment plan

## Current checkpoint

The data download and image/mask integrity audit are already complete. The existing unconditional WBCAtt+ DDPM run also completed 200,000 updates and generated/evaluated 2,000 samples. Do not repeat the download or that run merely to establish a baseline.

The frozen attribute manifest and the train/validation/test attribute summaries have now been generated from the already downloaded official CSV. The join checked all 10,298 image IDs, class labels, and split labels against the frozen manifest; 10,284 kept rows remain after excluding the 14 exact duplicates. Eosinophil-only class and class-plus-`cell_size` prompt manifests are prepared for train (1,871 rows) and validation (314 rows), with the same samples in each condition. Test prompts have not been generated or used.

## Immediate experiment: choose and validate one pilot attribute

1. Review `data/splits/attribute_audit/attribute_distribution.csv` and `attribute_cooccurrence.csv` alongside the dataset's official label definitions.
2. A count-supported candidate is **Eosinophil + `cell_size`**: the deduplicated training split contains 1,188 `big` and 683 `small` examples. Confirm the scientific meaning of these categories from the official documentation before treating them as morphology targets.
3. Keep the frozen split and exclude exact duplicates as already recorded. For training use only train rows; use validation for model selection; keep test untouched until final evaluation.
4. Select the generative implementation only after reviewing CytoDiff's repository and weight/dependency licenses. The [official paper](https://openaccess.thecvf.com/content/ICCV2025W/CVAMD/papers/Boada_CytoDiff_AI-Driven_Cytomorphology_Image_Synthesis_for_Medical_Diagnostics_ICCVW_2025_paper.pdf) reports Stable Diffusion 2.1 with LoRA, and the [official code repository](https://github.com/JanCarreras24/CytoDiff) describes academic/research use but has no standard license file in its top-level listing. The checkpoint and dependency terms also need review. Do not copy or depend on it until those terms are resolved.
5. Implement and smoke-test a **class-only** baseline and a matched **class + cell_size** model on the same architecture, resolution, train/validation split, sampling count, and seeds. The existing unconditional DDPM does not fill this class-only comparison.
6. Train an independent `cell_size` evaluator using only real training data, select it on validation, and report its performance on real test images before applying it to generated samples. Add blinded visual review and failure examples.
7. Compare target attribute accuracy and image quality/diversity. Only after this matched baseline is usable should a paired, same-noise single-attribute manipulation study proceed.

## Engineering gap before model jobs

The data audit, prompt-manifest builder, evaluation protocol, and class/morphology configuration templates are prepared. This repository intentionally does not carry the prior DDPM implementation or a DDPM smoke job. It does not yet contain an approved class-conditioned Stable Diffusion/LoRA implementation, approved model weights, or an independent attribute evaluator. Resolve code/weight terms and the official pilot-label definition before implementing and scheduling the matched Experiment A/B pilot.
