# Next experiment plan

## Current checkpoint

The data download and image/mask integrity audit are already complete. The existing unconditional WBCAtt+ DDPM run also completed 200,000 updates and generated/evaluated 2,000 samples. Do not repeat the download or that run merely to establish a baseline.

The frozen attribute manifest and the train/validation/test attribute summaries have now been generated from the already downloaded official CSV. The join checked all 10,298 image IDs, class labels, and split labels against the frozen manifest; 10,284 kept rows remain after excluding the 14 exact duplicates. Eosinophil-only class and class-plus-`cell_size` prompt manifests are prepared for train (1,871 rows) and validation (314 rows), with the same samples in each condition. Test prompts have not been generated or used.

## Immediate experiment: choose and validate one pilot attribute

1. Review `data/splits/attribute_audit/attribute_distribution.csv` and `attribute_cooccurrence.csv` alongside the dataset's official label definitions. The WBCAtt paper defines `big` as a WBC diameter greater than twice the diameter of neighboring RBCs; therefore this attribute is relative to the image's RBC reference, not simply the number of WBC pixels. Inspect whether the selected crops retain a usable RBC reference and account for crop/magnification effects.
2. A count-supported candidate is **Eosinophil + `cell_size`**: the deduplicated training split contains 1,188 `big` and 683 `small` examples. The category definition is documented; the remaining pilot check is whether this crop format preserves the RBC context needed to assess it.
   The existing 12-image Eosinophil contact sheet shows neighboring RBCs around the WBC in the sampled examples. This supports keeping the candidate for a pilot; check additional train/validation samples during evaluator validation because this contact sheet is only a sample.
3. Keep the frozen split and exclude exact duplicates as already recorded. For training use only train rows; use validation for model selection; keep test untouched until final evaluation.
4. Select the generative implementation only after reviewing CytoDiff's repository and weight/dependency licenses. The [official paper](https://openaccess.thecvf.com/content/ICCV2025W/CVAMD/papers/Boada_CytoDiff_AI-Driven_Cytomorphology_Image_Synthesis_for_Medical_Diagnostics_ICCVW_2025_paper.pdf) reports Stable Diffusion 2.1 with LoRA. The [official code repository](https://github.com/JanCarreras24/CytoDiff) describes academic/research use but has no standard license file in its top-level listing; its README points to a requirements file whose contents and version compatibility still need inspection. SD 2.1 model cards report a CreativeML Open RAIL++-M license; verify the actual selected checkpoint and its terms before use. Do not copy or depend on the code/checkpoint until these checks are complete.
5. Implement and smoke-test a **class-only** baseline and a matched **class + cell_size** model on the same architecture, resolution, train/validation split, sampling count, and seeds. The existing unconditional DDPM does not fill this class-only comparison.
6. Train an independent `cell_size` evaluator using only real training data, select it on validation, and report its performance on real test images before applying it to generated samples. Add blinded visual review and failure examples.
7. Compare target attribute accuracy and image quality/diversity. Only after this matched baseline is usable should a paired, same-noise single-attribute manipulation study proceed.

## Engineering gap before model jobs

The data audit, prompt-manifest builder, evaluation protocol, and class/morphology configuration templates are prepared. This repository intentionally does not carry the prior DDPM implementation or a DDPM smoke job. It does not yet contain an approved class-conditioned Stable Diffusion/LoRA implementation, approved model weights, or an independent attribute evaluator. Finish the RBC-context crop review and code/weight/dependency checks before implementing or scheduling the matched Experiment A/B pilot.
