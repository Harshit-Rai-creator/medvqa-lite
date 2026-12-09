import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import ViTModel, AutoModel, get_linear_schedule_with_warmup
from peft import LoraConfig, TaskType, get_peft_model

from .models import MedVQALite
from .utils import print_confusion_matrix, set_seed, wilson_interval


def run_experiment(
    train_dataset, val_dataset, device,
    test_dataset=None,
    r=4, alpha=8, dropout=0.1,
    target_modules=("query", "value"),
    run_name="experiment",
    num_epochs=10, patience=3, use_scheduler=True,
    seed=42, ablate=None, ckpt_dir="checkpoints",
):
    """
    Train on `train_dataset`, pick the best epoch on `val_dataset`, and (if
    given) report ONE final accuracy on `test_dataset` using that best epoch.

    `val_dataset` is used for early stopping / checkpoint selection, so its
    accuracy is optimistic. Report the test accuracy.

    Returns (best_val_acc, test_acc_or_None, model).
    """
    set_seed(seed)
    print(f"\n{'='*55}\nRunning: {run_name} (seed={seed}, ablate={ablate})\n"
          f"LoRA: r={r}, alpha={alpha}, dropout={dropout}, modules={target_modules}\n"
          f"{'='*55}")

    vit_local = ViTModel.from_pretrained("google/vit-base-patch16-224").to(device)
    for p in vit_local.parameters():
        p.requires_grad = False

    bert_local = AutoModel.from_pretrained(
        "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract"
    )
    lora_cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=r, lora_alpha=alpha, lora_dropout=dropout,
        target_modules=list(target_modules),
    )
    bert_lora_local = get_peft_model(bert_local, lora_cfg).to(device)

    model = MedVQALite(vit_local, bert_lora_local, ablate=ablate).to(device)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset, batch_size=8, shuffle=True, generator=generator
    )
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW([
        {"params": model.text_encoder.parameters(), "lr": 1e-4},
        {"params": model.cross_attn.parameters(),   "lr": 5e-4},
        {"params": model.fusion.parameters(),       "lr": 5e-4},
        {"params": model.closed_head.parameters(),  "lr": 5e-4},
    ], weight_decay=0.02)

    scheduler = None
    if use_scheduler:
        total_steps = len(train_loader) * num_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(total_steps * 0.1),
            num_training_steps=total_steps,
        )

    best_val_acc = 0.0
    epochs_without_improvement = 0
    os.makedirs(ckpt_dir, exist_ok=True)
    best_model_path = os.path.join(ckpt_dir, f"best_{run_name}.pt")

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        for pixel_values, input_ids, attention_mask, labels in tqdm(
            train_loader, desc=f"Epoch {epoch+1} Training"
        ):
            pixel_values = pixel_values.to(device)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            closed_logit, _, _ = model(pixel_values, input_ids, attention_mask)
            loss = criterion(closed_logit.squeeze(-1), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)
        val_acc = evaluate(model, val_loader, device)

        print(f"Epoch {epoch+1}/{num_epochs} | Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_without_improvement = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print("  → Early stopping")
                break

    model.load_state_dict(
        torch.load(best_model_path, map_location=device, weights_only=True)
    )
    print(f"\n{run_name} — Best Val Accuracy (used for model selection): {best_val_acc:.4f}")

    test_acc = None
    if test_dataset is not None:
        test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
        preds, labels = evaluate(model, test_loader, device, return_preds=True)
        print_confusion_matrix(labels, preds, f"{run_name} (TEST)")
        correct = sum(int(p == l) for p, l in zip(preds, labels))
        test_acc = correct / len(labels)
        lo, hi = wilson_interval(correct, len(labels))
        print(f"{run_name} — Test Accuracy: {test_acc:.4f} "
              f"({correct}/{len(labels)}, 95% CI {lo:.3f}–{hi:.3f})")
    else:
        preds, labels = evaluate(model, val_loader, device, return_preds=True)
        print_confusion_matrix(labels, preds, run_name)

    return best_val_acc, test_acc, model


def evaluate(model, loader, device, return_preds=False):
    model.eval()
    correct = total = 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for pixel_values, input_ids, attention_mask, labels in loader:
            pixel_values = pixel_values.to(device)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            closed_logit, _, _ = model(pixel_values, input_ids, attention_mask)
            preds = (torch.sigmoid(closed_logit.squeeze(-1)) > 0.5).float()

            correct += (preds == labels).sum().item()
            total += labels.size(0)

            if return_preds:
                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())

    if return_preds:
        return all_preds, all_labels
    return correct / total
