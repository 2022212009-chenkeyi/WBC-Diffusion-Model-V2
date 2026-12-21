# Experiment B pre-training audit

Audit date: 2026-12-15 UTC  
Status: audit completed; **B generator training has not started and is waiting for researcher review of the proposed protocol**.

## 1. Research question and pilot

Question: does adding a `cell_size` prompt help the class-only Eosinophil model generate images with the requested relative size?

Pilot: Eosinophil with the official literal values `big` and `small`. The WBCAtt paper defines a WBC as `big` when its diameter is greater than twice the diameter of neighboring RBCs. The CSV records the values as the strings `big` and `small`; it does not provide a numeric code. Do not infer size from raw pixel count alone.

## 2. Official CSV schema and label mapping

The official training CSV is `pbc_attr_v1_ccrop_train.csv`. Its columns are `img_name`, `label`, 11 morphology attributes, `path`, and `split`. The 11 attribute columns are `cell_size`, `cell_shape`, `nucleus_shape`, `nuclear_cytoplasmic_ratio`, `chromatin_density`, `cytoplasm_vacuole`, `cytoplasm_texture`, `cytoplasm_colour`, `granule_type`, `granule_colour`, and `granularity`. The source CSV uses `train`; official validation uses `val`; the frozen project manifest normalizes `val` to `validation`.

All class labels and all 11 attribute columns in the official training CSV were nonempty. In the Eosinophil training rows, all `cell_size` labels were exactly `big` or `small`; no missing or other values were found.

The official segmentation notebook documents mask values as: `0=Others`, `1=Cytoplasm`, `2=Nucleus`, `3=Platelets`, `4=RBC`, `5=Vacuoles`. Masks are aligned 360×360 semantic maps. They are not instance masks.

## 3. Sample counts and distributions

### Official author training CSV before project deduplication

| WBC class | Images |
|---|---:|
| Basophil | 744 |
| Eosinophil | 1,876 |
| Lymphocyte | 736 |
| Monocyte | 829 |
| Neutrophil | 1,984 |
| **Total** | **6,169** |

Across all training classes, `cell_size` is `big=3,293`, `small=2,876` (no missing values).

### Eosinophil pilot after applying the frozen duplicate policy

| Split | Total Eosinophils | `big` | `small` | Planned use |
|---|---:|---:|---:|---|
| Train | 1,871 | 1,188 | 683 | Generator training only |
| Validation | 314 | 192 | 122 | Checkpoint selection and evaluator validation |
| Test | No test images or individual rows used | Not used | Not used | Final evaluation only after B is fixed |

The five excluded duplicate Eosinophil train rows account for four `big` and one `small`. In the entire deduplicated train split, all classes have `cell_size=big: 3,285` and `small: 2,873`.

An earlier independent Eosinophil-only ResNet18 size evaluator was trained on train and selected on validation (epoch 17). Its validation accuracy was 79.62% and macro-F1 78.35% (`big` F1 83.59%; `small` F1 73.11%). It did not open test. This is a usable preliminary check, but its errors are large enough that generated-image scores must not be presented as ground truth.

During the source audit, a precomputed aggregate split-distribution CSV that includes overall test-split totals was also viewed. No test image or per-image test record was used to train/select a B model, choose prompts, or set the proposed generation mixture; that mixture is fixed from validation counts.

## 4. Preprocessing and relative-size context

The official image archive uses centered 360×360 crops. The CytoDiff loader used by A resizes images to 512 and then applies `RandomCrop(512)`. Since these WBCAtt+ crops are square, resizing gives 512×512 and the following 512 crop does not remove additional pixels. This preserves the WBC-to-RBC size ratio during A/B training, although the original 360 crop may already truncate cells near its edge.

A deterministic visual spot check inspected 20 Eosinophil train/validation crops (five for each split × `big`/`small` group); neighboring RBCs were visible in the sampled images. This supports a pilot, but is not an exhaustive check of all crops. The sheet is `docs/figures/wbcattplus_audit/eosinophil_cell_size_context_check.jpg`.

The official semantic masks can be used to explore relative-area measurements on real images. A fixed, untuned proxy was checked on all 314 validation Eosinophils: WBC equivalent diameter from cytoplasm+nucleus+vacuole area compared with the median of up to five nearby connected RBC components, with the paper's `>2×` rule. It achieved only 60.19% accuracy and 59.36% macro-F1; big recall was 37.50%. The semantic RBC regions can merge or fragment, so this proxy is **not reliable enough for primary conclusions**. It also cannot score generated images directly; that would require a separately validated segmentation predictor. Keep area results exploratory or omit them in the first B report.

## 5. Loader, prompt builder, and generation path

- The existing prompt builder preserves dataset values and produces prompts such as `peripheral blood smear image; cell_class=Eosinophil; cell_size=big`. `big`/`small` are the only change between B1 and B2.
- The upstream CytoDiff `DataDreamDataset` originally assigns one prompt string to every image in a class. Using it unchanged would train both labels under the same prompt. A small optional patch now reads a filename-to-prompt JSON map; with the variable unset, the original A behavior is unchanged. B's wrapper supplies the map for train and validation rows, so validation loss uses each image's correct label.
- Final code review found that the B wrapper also compares B's conditional manifest with A's class-only manifest, which have different schemas. This validation was split into two explicit readers and corrected before any B smoke or formal training ran. The smoke was canceled before execution, so the adapter still needs an end-to-end smoke after the protocol is approved.
- Diffusers sampling accepts prompt lists. The existing A sampler hard-codes the class-only prompt, so B needs a separate sampler rather than changing or overwriting A's script/checkpoints.
- The A generation settings to hold fixed are the same base-model revision and selected LoRA setup, DPM-Solver scheduler, 25 sampling steps, guidance 7.5, 512×512 output, and seed range 2026–2951.
- B's wrapper reads only train and validation prompt manifests. It does not load test rows. No B generator job is running; the queued small smoke-training job was canceled when this audit/review gate was requested.

## 6. Recommended complete Experiment B protocol

### Training

Train **one** morphology-conditioned model on all 1,871 Eosinophil train images. Each image receives its own literal `cell_size` prompt. Do not train separate big-only and small-only models: doing so would use 1,188 versus 683 images and confound the comparison with different training data and effective budgets. Treat B1 and B2 as two prompt conditions sampled from the same B checkpoint.

| Setting | Proposed value | Match to A |
|---|---|---|
| Data | Frozen kept Eosinophil train: 1,871; validation: 314 | Same sample IDs/splits |
| Prompt | Class-only prefix plus the row's literal `cell_size` | Only new condition is `cell_size` |
| Base model | SD 2.1 snapshot `4e63672c03103b6c636b8fb4119ba982469b2955` | Same |
| CytoDiff source | `2e6c6715cd82003a399d5253f9aea1af8c2764be`, with documented local per-image prompt patch | Same upstream source; small necessary adapter |
| Resolution | 512×512 | Same |
| LoRA | Rank 16; same UNet and text-encoder target modules; train text encoder | Same |
| Optimizer | AdamW, learning rate 1e-4 | Same |
| Batch/precision/seed | Batch 1, FP16, seed 2026 | Same |
| Budget | 10 epochs, 18,710 updates; no oversampling | Same rows and updates |
| Selection | Lowest fixed-noise validation denoising loss, evaluated with each validation image's own prompt | Same selection measure, correctly conditioned |
| Test | Never for training or checkpoint selection | Final evaluation only |

Keep the observed train imbalance (`big` 1,188 vs `small` 683); do not rebalance unless a separate plan is reviewed, because it changes the matched training recipe.

### B1/B2 generation and paired comparison

- From the single selected B checkpoint, generate B1 with `cell_size=big` and B2 with `cell_size=small`.
- Generate 926 images per condition, reusing the same 926 seeds as A (2026–2951) for both B1 and B2. This gives paired comparisons: same initial randomness, only the cell-size word changes.
- For a single 926-image B set used in the A-versus-B FID/KID comparison, make a deterministic mixture of 566 B1 and 360 B2 images. These proportions follow validation (`192/314` big, `122/314` small), not test labels. Select the B image for each seed according to a fixed seed-2026 schedule. Compare that 926-image mixture with the same held-out Eosinophil test set and extractor/settings used for A. Do not interpret a raw FID for an all-big set against a mixed real set as a pure image-quality score.
- Evaluate class recognition on B1 and B2 separately. Evaluate `cell_size` on both using the independent evaluator, first reporting its accuracy on real held-out test images. Compare B1's predicted-big rate with B2's predicted-big rate and with the class-only A baseline; include the evaluator's uncertainty and error rates.
- Select a fixed-seed random sample and the lowest-confidence examples from each condition for visual inspection. Include nearest-training-image review. Do not claim medical validity from classifier scores alone.
- Use the mask-area proxy only as exploratory evidence; it failed the validation reliability check. Do not use it as a primary score unless a proper generated-image segmenter is separately validated.

## 7. Differences from the supplied GPT proposal

**Same:** the question, Eosinophil class, `cell_size` values, pre-training audit gate, matched A/B settings, separate B1/B2 prompts, independent evaluators, quality metrics, and visual inspection.

**Refinements:** (1) use one model trained with per-image big/small prompts, then treat B1/B2 as paired sampling conditions; separate big-only/small-only training would confound data count and training budget. (2) Generate 926 samples for each B condition with shared seeds, then form the matched 926-image mixture for overall FID/KID using validation proportions, keeping test labels out of generation choices. (3) Treat mask-derived size as optional because the validation proxy performed poorly and no generated-image segmenter exists. (4) Report the existing cell-size evaluator's 79.62% validation accuracy as a limitation, not a definitive oracle.

No A checkpoint, A generated output, or A result was overwritten. No B generator weights have been trained. B formal training must wait until the researcher reviews this audit and approves the final protocol.

## Sources

- [WBCAtt paper: cell-size definition and relative RBC reference](https://papers.nips.cc/paper/2023/file/9f34484e5b8d87f09cc58c292a1c9f5d-Paper-Datasets_and_Benchmarks.pdf)
- [Official WBCAtt+ repository README: CSV fields and dataset files](https://github.com/apple2373/wbcattplus)
- [Official WBCAtt+ visualization notebook: crop description and segmentation class mapping](https://github.com/apple2373/wbcattplus/blob/main/data/PBC/pbcseg_final_v1_viz.ipynb)
