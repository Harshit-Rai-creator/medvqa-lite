import hashlib
import random

import torch
from torch.utils.data import Dataset


def _is_closed(sample):
    return sample["answer"].lower() in ("yes", "no")


class _ClosedBase(Dataset):
    """Shared image/question encoding for yes/no VQA datasets."""

    def __init__(self, feature_extractor, tokenizer, max_length=64):
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer
        self.max_length = max_length

    def _get_sample(self, idx):
        raise NotImplementedError

    def __getitem__(self, idx):
        sample = self._get_sample(idx)
        image = sample["image"].convert("RGB")
        pixel_values = self.feature_extractor(
            images=image, return_tensors="pt"
        )["pixel_values"].squeeze(0)

        tokens = self.tokenizer(
            sample["question"],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
        )
        input_ids = tokens["input_ids"].squeeze(0)
        attention_mask = tokens["attention_mask"].squeeze(0)

        label = torch.tensor(
            1.0 if sample["answer"].lower() == "yes" else 0.0, dtype=torch.float
        )
        return pixel_values, input_ids, attention_mask, label


class ClosedDataset(_ClosedBase):
    def __init__(self, dataset_split, feature_extractor, tokenizer,
                 max_length=64, samples=None):
        super().__init__(feature_extractor, tokenizer, max_length)
        if samples is None:
            samples = [s for s in dataset_split if _is_closed(s)]
        self.samples = samples
        print(f"Closed questions found: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def _get_sample(self, idx):
        return self.samples[idx]


class CombinedClosedDataset(_ClosedBase):
    def __init__(self, dataset_splits, feature_extractor, tokenizer, max_length=64):
        super().__init__(feature_extractor, tokenizer, max_length)
        from datasets import concatenate_datasets  # Hugging Face `datasets`

        filtered = [split.filter(_is_closed) for split in dataset_splits]
        self.data = concatenate_datasets(filtered)
        print(f"Total combined closed questions: {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def _get_sample(self, idx):
        return self.data[idx]


def split_by_image(dataset, val_fraction=0.1, seed=42):
    """
    Split a ClosedDataset into (train, val) so that all questions about the
    same image land on the same side. VQA-RAD has several questions per
    image, so a plain random split leaks images between train and val.

    Use this to carve a validation set out of the *train* split (for early
    stopping / checkpoint selection) and keep the official test split for a
    single final evaluation.
    """
    groups = {}
    for i, s in enumerate(dataset.samples):
        key = hashlib.md5(s["image"].convert("RGB").tobytes()).hexdigest()
        groups.setdefault(key, []).append(i)

    keys = sorted(groups)
    random.Random(seed).shuffle(keys)

    target = int(round(len(dataset.samples) * val_fraction))
    val_idx, train_idx = [], []
    for k in keys:
        (val_idx if len(val_idx) < target else train_idx).extend(groups[k])

    def make(idx):
        return ClosedDataset(
            None, dataset.feature_extractor, dataset.tokenizer,
            dataset.max_length, samples=[dataset.samples[i] for i in idx],
        )

    return make(sorted(train_idx)), make(sorted(val_idx))
