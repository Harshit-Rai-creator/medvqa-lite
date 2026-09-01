import torch
from torch.utils.data import Dataset
from datasets import concatenate_datasets


class ClosedDataset(Dataset):
    def __init__(self, dataset_split, feature_extractor, tokenizer, max_length=64):
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = [
            s for s in dataset_split if s["answer"].lower() in ["yes", "no"]
        ]
        print(f"Closed questions found: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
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


class CombinedClosedDataset(Dataset):
    def __init__(self, dataset_splits, feature_extractor, tokenizer, max_length=64):
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer
        self.max_length = max_length

        filtered = [
            split.filter(lambda x: x["answer"].lower() in ["yes", "no"])
            for split in dataset_splits
        ]
        self.data = concatenate_datasets(filtered)
        print(f"Total combined closed questions: {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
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
