import random
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, classification_report


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def print_confusion_matrix(all_labels, all_preds, run_name=""):
    cm = confusion_matrix(all_labels, all_preds)
    print(f"\nConfusion Matrix — {run_name}")
    print("                Predicted No   Predicted Yes")
    print(f"Actual No       {cm[0,0]:10d}   {cm[0,1]:10d}")
    print(f"Actual Yes      {cm[1,0]:10d}   {cm[1,1]:10d}")
    print()
    print(classification_report(all_labels, all_preds, target_names=["No", "Yes"]))

    yes_ratio = sum(all_labels) / len(all_labels)
    print(f"Val set Yes ratio: {yes_ratio:.1%}  No ratio: {1-yes_ratio:.1%}")
    print(f"Naive 'always Yes' accuracy would be: {yes_ratio:.1%}")
    print(f"Naive 'always No'  accuracy would be: {1-yes_ratio:.1%}")
