# CytoDiff training source

The three files in `training/` are copied from `JanCarreras24/CytoDiff` at
commit `2e6c6715cd82003a399d5253f9aea1af8c2764be` (2026-02-28): `main.py`,
`config.py`, and `util.py`. The class/prompt mapping is a small WBCAtt+ adapter
in this folder; unrelated datasets and classifiers were not copied.

The Experiment A runner supplies the selected WBCAtt+ prompt and the SD 2.1
model/tokenizer paths at runtime. A small patch saves validation and final
samples into the run directory. Gradient checkpointing is disabled for the
smoke: inspection of the first smoke's saved tensors showed that enabling it
left text-encoder LoRA weights unchanged. The implementation follows the
CytoDiff paper:

Jan Carreras Boada, Rao Muhammad Umer, and Carsten Marr. “CytoDiff: AI-Driven
Cytomorphology Image Synthesis for Medical Diagnostics.” ICCV Workshops, 2025,
pp. 1136–1144. DOI: 10.1109/ICCVW69036.2025.00122.

Upstream: <https://github.com/JanCarreras24/CytoDiff>
