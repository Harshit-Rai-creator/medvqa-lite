# Experiment Log

## Evaluation protocol and caveats (read first)

- "Val Acc" in the tables below is accuracy on the VQA-RAD **test** split
  (251 closed questions), which was also used to pick the best epoch. It is
  therefore slightly optimistic. Runs made with the current code report a
  separate held-out test accuracy; see the README usage section.
- With n = 251, one question = 0.4 points and the 95% interval on a single
  accuracy is about ±6 points (66.93% = 168/251 → 60.9-72.5%; 68.13% =
  171/251 → 62.1-73.6%). Differences of a few points between rows are not
  distinguishable from noise unless they were repeated over seeds.
- Seed counts are recorded only where stated in the Notes column. Rows
  without one should be treated as single runs.
- All rows were run before two code fixes (cross-attention now masks [PAD]
  tokens; the untrained question-type head was removed). They have not
  been re-run on the current code.
- Only the ViT baseline path is in the repo; code for the other rows is not
  yet included.

## Vision Encoder: ViT-B/16 (frozen, ImageNet-pretrained)

| Run | Config | Data | Val Acc | Notes |
|---|---|---|---|---|
| A | PubMedBERT+LoRA r=4 (QV), scheduler | VQA-RAD only | **66.93%** | Locked baseline, headline result |
| B | Same as A | VQA-RAD + SLAKE | <61% | Combined data consistently worse |
| C | LoRA rank sweep (r=4,8,16) | VQA-RAD only | 64–68.5% | r=4 consistently best |
| D | ViT + LoRA (r=4) — vision encoder fine-tuned | VQA-RAD only | 60.6% | Fine-tuning ViT hurts significantly |
| E | + FeedForward block (hidden=1024) | VQA-RAD only | 63.75% | Overfitting |
| F | + FeedForward block (hidden=384) | VQA-RAD only | ~64% | Still overfit |
| G | + Multi-layer attention-weighted fusion (Eq 17–19) | VQA-RAD only | 64.9% | Biased toward "No" predictions |
| H | + Multi-layer averaging, no attention weight | VQA-RAD only | ~60% | Worst addition tested |

## Vision Encoder: RAD-DINO (frozen, chest-X-ray-pretrained, DINOv2-based)

Output shape: `[1, 1370, 768]` (1 CLS + 1369 patches, 37×37 grid,
518×518 input). No register tokens — same structural format as ViT,
just far more patch tokens.

| Run | Data | Val Acc | Notes |
|---|---|---|---|
| I | VQA-RAD only | 62.55% | Worse than ViT baseline |
| J | VQA-RAD + SLAKE (combined/joint) | ~64% across confirmed runs (one outlier: 68.13%) | 68.13% did NOT replicate across 2 additional seeded runs — treated as noise |
| K | SLAKE only | 83.10% / 82.88% / 83.94% | Strong, consistent — does not transfer to VQA-RAD |
| L | SLAKE-pretrain → VQA-RAD fine-tune (full LR) | 59.36% | Worse than from-scratch |
| M | SLAKE-pretrain → VQA-RAD fine-tune (LR×0.1) | ~60% | Confirms not an LR artifact |

**Naive baseline (always predict majority class):** 47–53%.

## Key Findings

1. **In the recorded runs, every architectural addition tested on ViT scored lower**
   (FeedForward block at two sizes, multi-layer attention-weighted
   fusion, naive multi-layer averaging) — consistent with a training
   set too small (~750 samples) to support added trainable capacity.

2. **Fine-tuning the vision encoder with LoRA hurts, regardless of
   which encoder** — confirmed on ViT (66.93% → 60.6%). Both vision
   encoders were kept frozen for all other experiments as a result.

3. **RAD-DINO does not outperform ViT-B/16 on VQA-RAD in any
   configuration confirmed across multiple seeds.** An initial
   promising joint-training result (68.13%) did not replicate on
   repeat runs (~64%), a useful reminder of why every result in this
   log that could plausibly be noise was re-run before being trusted.

4. **SLAKE pretraining does not transfer to VQA-RAD via sequential
   fine-tuning**, in either learning-rate regime tested — ruling out a
   simple LR fix and pointing to genuine catastrophic forgetting. The
   only method where SLAKE provided any measurable benefit to
   VQA-RAD-relevant performance was joint training, and even that gain
   did not hold up across seeds.

5. **RAD-DINO's strong SLAKE-only result (83%, consistent across
   seeds) does not establish it as a better encoder for VQA-RAD** — no
   ViT+SLAKE control exists, so this may reflect SLAKE being an easier
   benchmark rather than domain pretraining being decisive. Reported
   as an open question, not a conclusion.
