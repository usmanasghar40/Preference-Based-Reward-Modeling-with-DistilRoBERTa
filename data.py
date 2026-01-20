import json
from torch.utils.data import Dataset
from transformers import AutoTokenizer


class PreferenceDataset(Dataset):
    def __init__(self, path, model_name="distilroberta-base", max_len=256):
        self.samples = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                self.samples.append(json.loads(line))
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def encode_pair(self, prompt, response):
        text = f"Prompt: {prompt}\nResponse: {response}"
        return self.tokenizer(
            text,
            max_length=self.max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

    def __getitem__(self, idx):
        ex = self.samples[idx]
        a = self.encode_pair(ex["prompt"], ex["response_a"])
        b = self.encode_pair(ex["prompt"], ex["response_b"])
        label = ex["label"]
        return {
            "input_ids_a": a["input_ids"].squeeze(0),
            "attention_mask_a": a["attention_mask"].squeeze(0),
            "input_ids_b": b["input_ids"].squeeze(0),
            "attention_mask_b": b["attention_mask"].squeeze(0),
            "label": label,
        }
