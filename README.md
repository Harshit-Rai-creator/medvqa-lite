# MedVQALite — Medical Visual Question Answering (Phase 1)

A multimodal system for answering clinical yes/no questions about
medical images (X-ray, CT, MRI), built around a custom bidirectional
cross-modal attention and gated fusion architecture, inspired by
recent medical VQA research.

**Status: Phase 1 complete (closed/yes-no questions).**
**Phase 2 (open-ended question generation) planned, not yet started.**

## Results

**Headline result: 66.9% validation accuracy on VQA-RAD closed
(yes/no) questions**
(ViT-B/16, frozen + PubMedBERT/LoRA r=4 + custom cross-modal gated
fusion)

Naive baseline (always predict the majority class): 47–53%

This represents meaningful, non-trivial learning — confirmed via
confusion matrix analysis showing roughly balanced error rates across
both classes, ruling out class-bias exploitation as the source of the
accuracy.

A follow-up investigation tested swapping the vision encoder for
**RAD-DINO** (a DINOv2-based model pretrained on chest X-rays) and
introducing a second dataset, SLAKE. After confirming results across
multiple random seeds:

- RAD-DINO does **not** outperform ViT-B/16 on VQA-RAD in any tested
  configuration (frozen, VQA-RAD alone, or joint training with SLAKE)
- RAD-DINO performs strongly on SLAKE alone (83%, consistent across
  seeds) — but this does not transfer to VQA-RAD performance, and no
  ViT+SLAKE control exists to confirm whether this reflects RAD-DINO's
  domain pretraining specifically or SLAKE being an inherently easier
  benchmark
- An initially promising RAD-DINO + combined-data result (68.1%) did
  **not** replicate on repeat runs (~64%) — a useful reminder, kept in
  this README deliberately, that single-run results in small-dataset
  settings are not reliable without seed-averaging

**Conclusion: ViT-B/16 remains the vision encoder used going forward.**

Full experiment log: [`results/results_summary.md`](results/results_summary.md)

## Architecture

Image → ViT-B/16 (frozen) ──────┐
│
Bidirectional Cross-Modal Attention
│
Question → PubMedBERT + LoRA ───┘
│
Gated Fusion
(two independent sigmoid gates —
alpha, beta — learn how vision- or
text-dependent each question is,
without being forced to sum to 1)
│
Question-Type Classifier
(closed vs. open-ended)
│
Closed-Question Head
(sigmoid → Yes/No)


- **Vision encoder:** ViT-B/16, frozen throughout — fine-tuning it
  with LoRA was tested and consistently hurt performance
- **Text encoder:** PubMedBERT + LoRA (r=4, query/value adapters) —
  chosen after a rank sweep (r=4, 8, 16) showed lower rank
  consistently outperforming higher rank on this dataset size
- **Fusion:** custom bidirectional cross-attention (text attends to
  image patches, image attends to text tokens), followed by a learned
  gated combination

## What Didn't Work

Every architectural addition tested on top of the base fusion pipeline
**degraded performance**, and each was kept, measured, and reported
rather than discarded quietly:

| Addition | Result | Diagnosis |
|---|---|---|
| Feedforward block after fusion (hidden=1024) | 66.9% → 63.75% | Overfitting — too much added capacity for ~750 training samples |
| Feedforward block (hidden=384, smaller) | 66.9% → ~64% | Still overfit, smaller size didn't fix it |
| Multi-layer ViT attention-weighted fusion (paper Eq 17–19) | 66.9% → 64.9% | ImageNet-pretrained attention isn't medically meaningful; likely suppressed clinically relevant patches |
| Multi-layer feature averaging (no attention weighting) | 66.9% → ~60% | Naive averaging diluted well-formed high-level features with cruder low-level ones |
| LoRA fine-tuning of the vision encoder itself | 66.9% → 60.6% | Vision encoder overfit rapidly on limited data |
| Combining VQA-RAD + SLAKE for training (ViT) | 66.9% → <61% | Domain mismatch between datasets |
| RAD-DINO vision encoder, replacing ViT | 66.9% → 62.6% (VQA-RAD alone) | Domain-pretrained encoder did not transfer better than ImageNet ViT |
| Sequential SLAKE→VQA-RAD transfer learning (2 LR regimes) | Both worse than from-scratch | Catastrophic forgetting, not a learning-rate artifact |

The consistent pattern — nearly every added component hurting rather
than helping — reflects the real constraint of this project: VQA-RAD's
closed-question training set is small (~750 samples), and it
punishes added trainable capacity more than it rewards architectural
sophistication.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```python
from src.utils import set_seed
from src.dataset import ClosedDataset
from src.train import run_experiment
from transformers import AutoImageProcessor, AutoTokenizer
from datasets import load_dataset

set_seed(42)
dataset = load_dataset("flaviagiammarino/vqa-rad")
feature_extractor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224")
tokenizer = AutoTokenizer.from_pretrained("microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract")

train_ds = ClosedDataset(dataset["train"], feature_extractor, tokenizer)
val_ds = ClosedDataset(dataset["test"], feature_extractor, tokenizer)

best_acc, model = run_experiment(
    train_ds, val_ds, device="cuda",
    r=4, alpha=8, dropout=0.1,
    target_modules=("query", "value"),
    run_name="phase1_final",
)
```

## Phase 2 Plan: Open-Ended Question Answering

Closed (yes/no) questions are handled via classification (above).
Open-ended questions (e.g. "what organ is this?") will **not** use
classification.

**Why not:** VQA-RAD's open answers have a severe long-tail
distribution — 430 unique answers, and even a generous top-100
vocabulary covers only 47.5% of samples. Bucketing the rest into an
"OTHER" class was analyzed and rejected: with over half the labels
collapsing into one bucket, a classifier can trivially minimize loss
by always predicting "OTHER" without learning anything clinically
meaningful. This is a structural property of the dataset, not
something a larger or smaller vocabulary fixes.

**Approach:** Generative answer production via **FLAN-T5-Small**,
conditioned on the same fused multimodal representation that already
feeds the closed-question head.

Planned steps:
1. Replace the closed-question head with a FLAN-T5-Small decoder
   cross-attending to the fused `[batch, 768]` representation
2. Fine-tune on VQA-RAD's open-question subset (~400–450 samples with
   non-degenerate answers)
3. Evaluate with BLEU-1/BLEU-4, appropriate for a generation task
4. Extend Grad-CAM and MC Dropout (planned for Phase 1 completion) to
   the open-question path

## Roadmap

- [x] Phase 1: closed (yes/no) question classification — 66.9% val acc
- [x] Vision encoder comparison (ViT vs. RAD-DINO) — ViT confirmed better
- [ ] Grad-CAM visual explanations
- [ ] Monte Carlo Dropout uncertainty estimation
- [ ] Phase 2: open-ended question generation (FLAN-T5-Small)
- [ ] Streamlit demo + HuggingFace Spaces deployment
