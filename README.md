# MedVQALite — Medical Visual Question Answering (Phase 1)

A small multimodal model for answering clinical yes/no questions about
medical images (X-ray, CT, MRI), built around a custom bidirectional
cross-modal attention and gated fusion architecture, inspired by recent
medical VQA research.

**Status:** Phase 1 (closed / yes-no questions) is implemented and has an
experiment log. Grad-CAM, MC Dropout and Phase 2 (open-ended answering)
are **not started**. See [Known limitations](#known-limitations) before
relying on any number below.

## Results

**VQA-RAD closed (yes/no) questions: 66.9% (168 / 251), 95% CI ≈ 61–73%**
(ViT-B/16 frozen + PubMedBERT/LoRA r=4 + cross-modal gated fusion)

Naive baseline (always predict the majority class): 47–53%.

Confusion-matrix output for this run showed roughly balanced errors across
Yes and No, so the accuracy is not just class-bias exploitation. (The
confusion matrix itself was not saved to the repo; `run_experiment` now
prints it, together with a confidence interval, for every run.)

> **How to read this number.** It was produced on the VQA-RAD test split,
> which was *also* used to choose the best epoch (early stopping), so it is
> a best-of-N-epochs figure and slightly optimistic. It also predates two
> fixes made to this repo afterwards (padding mask in the cross-attention,
> removal of an untrained question-type head). The model must be re-run
> with the current code (see Roadmap) before the headline is final.
> With only 251 test questions, one question is 0.4 points and the 95%
> interval is about ±6 points, so differences of a few points between runs
> are within noise.

### Vision-encoder follow-up (RAD-DINO, SLAKE)

A follow-up swapped the encoder for **RAD-DINO** (DINOv2-based, pretrained
on chest X-rays) and added a second dataset, SLAKE:

- RAD-DINO did not beat ViT-B/16 on VQA-RAD in any tested configuration
  (frozen, VQA-RAD alone, or joint training with SLAKE).
- RAD-DINO reaches ~83% on SLAKE alone, consistently across seeds. This
  does not transfer to VQA-RAD, and there is no ViT+SLAKE control, so it
  is unknown whether this reflects domain pretraining or SLAKE simply being
  an easier benchmark.
- An early RAD-DINO + combined-data result (68.1% = 171 / 251, i.e. 3
  questions above the baseline) did not replicate on repeat runs (~64%).
  It is kept here as a reminder that single-run results on small datasets
  are unreliable without seed-averaging.

**Decision: ViT-B/16 is kept as the vision encoder.**

Full log: [`results/results_summary.md`](results/results_summary.md)

For context: published methods on VQA-RAD closed questions are commonly
reported well above this level (roughly the high 70s to 80s %; check the
papers for exact numbers and protocols). This project is a small-data
exploration of fusion design and negative results, not a competitive
result.

## Architecture

```
Image    -> ViT-B/16 (frozen) ---------+
                                       v
                    Bidirectional cross-modal attention
                    (text -> image patches, image -> text tokens;
                     [PAD] tokens masked out of the image -> text branch)
                                       ^
Question -> PubMedBERT + LoRA (r=4) ---+
                                       |
                              Gated fusion
        (two independent sigmoid gates, alpha and beta, weight the
         text-attended and image-attended CLS vectors; they are not
         forced to sum to 1)
                                       |
                          Closed head (1 logit)
                          sigmoid -> Yes / No
```

- **Vision encoder:** ViT-B/16, frozen. LoRA fine-tuning it was tried and
  scored lower (60.6% in one run).
- **Text encoder:** PubMedBERT + LoRA (r=4, query/value). A rank sweep
  (r = 4, 8, 16) favoured r=4 (range across the sweep: 64-68.5%).
- **Fusion:** custom bidirectional cross-attention followed by learned gated
  combination.
- **Ablation switch:** `MedVQALite(..., ablate="no_image" | "no_text")`
  zeroes one modality, giving image-only / question-only baselines.
- An earlier version also had a question-type (closed vs open) classifier
  head. It was never trained (the dataset is filtered to yes/no) and did not
  affect predictions, so it was removed. It belongs in Phase 2, when open
  questions are added.

## What Didn't Work

Additions tested on top of the base fusion pipeline all scored lower than
the 66.9% baseline in the runs recorded here. Treat these as hints, not
established effects: most deltas are within the ±6 point noise band of a
251-question test set, and the log does not record seed counts for most
rows. The "Hypothesis" column is the explanation I think is most likely,
not something that was tested.

| Addition | Result | Hypothesis |
|---|---|---|
| Feedforward block after fusion (hidden=1024) | 66.9% → 63.75% | Overfitting: too much added capacity for ~750 training samples |
| Feedforward block (hidden=384) | 66.9% → ~64% | Same; smaller size did not help |
| Multi-layer ViT attention-weighted fusion (paper Eq 17-19) | 66.9% → 64.9% | ImageNet-pretrained attention may not be medically meaningful; predictions skewed toward "No" |
| Multi-layer feature averaging | 66.9% → ~60% | Low-level features diluted the high-level ones |
| LoRA fine-tuning of the vision encoder | 66.9% → 60.6% | Overfits quickly on limited data |
| VQA-RAD + SLAKE joint training (ViT) | 66.9% → <61% | Domain mismatch between datasets |
| RAD-DINO instead of ViT | 66.9% → 62.6% (VQA-RAD alone) | Domain pretraining did not help here |
| Sequential SLAKE → VQA-RAD (2 LR regimes) | 59-60% | Forgetting; not fixed by a lower learning rate |

The consistent direction (extra trainable capacity not helping) fits the
main constraint of the project: the closed-question training set is small
(~750 samples).

## Setup

```bash
pip install -r requirements.txt          # add -r requirements-dev.txt for tests
pytest -q                                # CPU-only, downloads no weights
```

## Usage

```python
from datasets import load_dataset
from transformers import AutoImageProcessor, AutoTokenizer

from src.dataset import ClosedDataset, split_by_image
from src.train import run_experiment

dataset = load_dataset("flaviagiammarino/vqa-rad")
feature_extractor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224")
tokenizer = AutoTokenizer.from_pretrained("microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract")

full_train = ClosedDataset(dataset["train"], feature_extractor, tokenizer)
test_ds    = ClosedDataset(dataset["test"],  feature_extractor, tokenizer)

# Validation set for early stopping comes from the TRAIN split, grouped by
# image so the same image never appears on both sides. The test split is
# only used once, at the end.
train_ds, val_ds = split_by_image(full_train, val_fraction=0.1, seed=42)

val_acc, test_acc, model = run_experiment(
    train_ds, val_ds, device="cuda", test_dataset=test_ds,
    r=4, alpha=8, dropout=0.1, target_modules=("query", "value"),
    run_name="phase1_seed42", seed=42,
)
```

Report the mean ± std of `test_acc` over several seeds (for example 5), and
run the same loop with `ablate="no_image"` and `ablate="no_text"` for the
baselines. Checkpoints are written to `checkpoints/` (git-ignored).

## Known limitations

- The headline number was selected on the test split and predates the
  code fixes above; it has not been re-run on the current pipeline.
- Test set is 251 questions; most reported differences are within noise.
- Only the ViT-B/16 + PubMedBERT path is in this repo. The code for the
  RAD-DINO, SLAKE, rank-sweep, feedforward and multi-layer experiments is
  not included, so rows B-M in the log cannot be reproduced from here yet.
- No question-only / image-only baseline has been run yet, so it is not
  shown that the image contributes beyond language priors in the questions.
- Grad-CAM and MC Dropout are not implemented.
- No license file has been added; add one before others reuse the code.

## Phase 2 Plan: Open-Ended Question Answering

Closed (yes/no) questions use classification (above). Open-ended questions
(e.g. "what organ is this?") will **not** use classification.

**Why not:** VQA-RAD's open answers have a severe long tail: 430 unique
answers, and even a top-100 vocabulary covers only 47.5% of samples.
Bucketing the rest into an "OTHER" class was analysed and rejected: with
over half the labels in one bucket, a classifier can minimise loss by
always predicting "OTHER". This is a property of the dataset, not
something vocabulary size fixes.

**Approach:** generative answers with **FLAN-T5-Small**, conditioned on the
same fused multimodal representation that feeds the closed head.

Planned steps:
1. Replace the closed head with a FLAN-T5-Small decoder cross-attending to
   the fused `[batch, 768]` representation.
2. Fine-tune on VQA-RAD's open-question subset (~400-450 samples with
   non-degenerate answers).
3. Evaluate with BLEU-1 / BLEU-4.
4. Reintroduce a question-type classifier to route closed vs open
   questions.
5. Add Grad-CAM and MC Dropout (once implemented for Phase 1) to the
   open-question path.

## Roadmap

- [x] Phase 1 model: closed (yes/no) classification, ViT-B/16 + PubMedBERT/LoRA
- [x] Vision-encoder comparison (ViT vs RAD-DINO): ViT kept
- [x] Fix cross-attention padding mask; drop untrained question-type head
- [x] Held-out test protocol, image-grouped validation split, seeds, CI
- [ ] Re-run baseline on the current pipeline, 5+ seeds, report mean ± std
- [ ] Question-only and image-only baselines (`ablate=`)
- [ ] Commit the RAD-DINO / SLAKE / ablation experiment code and saved logs
- [ ] Grad-CAM visual explanations
- [ ] Monte Carlo Dropout uncertainty estimation
- [ ] Phase 2: open-ended answering (FLAN-T5-Small)
- [ ] Streamlit demo + HuggingFace Spaces deployment
