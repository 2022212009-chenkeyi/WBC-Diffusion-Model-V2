# WBCAtt+ split integrity report

The official split labels were retained and normalized from `val` to `validation`. The already completed exact pixel duplicate review removed 14 rows deterministically, leaving 6,158 train, 1,028 validation, and 3,098 test images. The frozen manifest hash is `811ad1d2a92fb9c19b647ca7e8cd204228801a26de8c65299dd36b51fd5c14bc`; the per-image duplicate decisions are in `data/splits/wbcattplus-duplicate-decisions.csv`.

The prior audit found six exact duplicate groups crossing source splits and resolved them by retaining the test copy when applicable. Its first audit script reported 1,030 split errors because it did not normalize the source's `val` spelling; all were that naming mismatch. The finalization step normalized it, applied deterministic duplicate exclusions, and verified no remaining exact cross-split duplicates.

No patient or slide identifiers were present in the available annotation table. Thus image-level duplicate leakage was checked, but independence by patient or slide cannot be established from the available metadata. Do not describe the official split as patient-level independent.
