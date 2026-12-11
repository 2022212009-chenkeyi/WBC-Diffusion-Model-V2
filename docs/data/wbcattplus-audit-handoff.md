# WBCAtt+ audit handoff

The dataset was downloaded before this v2 workspace was created. Do not repeat the download.

## Existing data and provenance

- Dataset: `apple2373/wbcattplus` on Hugging Face; the 2026-11-07 download record reports MIT licensing and cites the author repository.
- Existing archive: `/projects/_hdd/keyi005hdd/dinobloom/raw/wbcattplus/pbcseg_final_v1.tar` (190,085,120 bytes; SHA-256 `2a1730ce3a772e34bd1089b1aec44597e75b94ab0d26fbe697cb1189a9155090`).
- Extracted images and masks: `/projects/_hdd/keyi005hdd/dinobloom/raw/wbcattplus/pbcseg_final_v1/`.
- Official annotation CSVs: `/projects/_hdd/keyi005hdd/dinobloom/raw/wbcattplus/annotations/`, including `pbc_attr_v1_ccrop_all.csv` and the train/val/test files.
- Existing download and full audit reports are preserved in this directory. Frozen deduplicated manifest, duplicate decisions, and deduplication report are in `data/splits/`.

## Completed checks (from the prior run records)

- 10,298 JPGs and 10,298 matching PNG masks decoded; all reported as 360 × 360, image RGB, mask grayscale with values 0–4.
- The audit found 14 exact decoded-pixel duplicate groups. One copy per group was retained deterministically, prioritizing test copies across splits. The frozen manifest keeps 10,284 records: train 6,158; validation 1,028; test 3,098.
- The frozen manifest SHA-256 is `811ad1d2a92fb9c19b647ca7e8cd204228801a26de8c65299dd36b51fd5c14bc`.
- Prior contact sheets for five cell classes are preserved under `docs/figures/wbcattplus_audit/`.
- The source did not provide patient or slide IDs, so patient-level split independence has not been established.

## v2 recheck (2026-12-11)

- Recomputed the archive SHA-256; it matches the recorded download hash above. No download was repeated.
- Re-decoded all 10,298 JPGs and 10,298 paired masks from the existing HDD directory. The current audit reported zero file/pair/format/split errors; every image was RGB 360 × 360.
- Rebuilt the deduplicated manifest from the recheck and compared it with the frozen manifest. Both SHA-256 values are `811ad1d2a92fb9c19b647ca7e8cd204228801a26de8c65299dd36b51fd5c14bc`.
- Rejoined the 11 official attribute columns to all 10,298 rows and checked ID, class, and split agreement. The retained 10,284 rows have no empty values in those columns.
- The full audit scratch outputs were written under `/tmp/wbcattplus-v2-recheck/`; source files and archived data were not modified.

## Attribute audit added in v2

The prior audit focused on file integrity and class counts. The v2 script `scripts/build_wbcattplus_attribute_manifest.py` joined the official annotation CSV to the frozen manifest using all 10,298 image IDs and verified class and split agreement. It retained all 11 literal attribute columns, excluded the same 14 duplicate rows from statistics, and found zero empty values in the retained rows. It did not download or alter the source dataset.

Generated outputs are in `data/splits/attribute_audit/`: joined attribute manifest, class and attribute distribution CSVs, pairwise co-occurrence CSV, and `dataset_summary.json`. Review these alongside the official label definitions before selecting a pilot. Preserve source category spellings; do not infer medical definitions or turn missing values into negatives.

The WBCAtt paper defines a `big` cell as a WBC whose diameter is greater than twice the diameter of neighboring RBCs. Since `cell_size` is a relative measurement, inspect the crop contact sheets for RBC context before using this attribute as a generation target. The paper also describes a potential crop/magnification confound for cell-size prediction in a different dataset; see its [attribute definition](https://papers.nips.cc/paper/2023/file/9f34484e5b8d87f09cc58c292a1c9f5d-Paper-Datasets_and_Benchmarks.pdf).

The 12-sample Eosinophil contact sheet shows neighboring RBCs in the inspected examples. This is encouraging for `cell_size` as a pilot condition, but does not establish RBC context across the full dataset.
