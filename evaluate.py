import argparse
import torch
from torch.utils.data import DataLoader

from data import PreferenceDataset
from model import RewardModel


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--model_name", default="distilroberta-base")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_len", type=int, default=256)
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = PreferenceDataset(args.data_path, args.model_name, args.max_len)
    loader = DataLoader(ds, batch_size=args.batch_size)

    model = RewardModel(args.model_name)
    model.load_state_dict(
        torch.load(f"{args.model_dir}/pytorch_model.bin", map_location=device)
    )
    model.to(device)
    model.eval()

    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            input_ids_a = batch["input_ids_a"].to(device)
            attention_mask_a = batch["attention_mask_a"].to(device)
            input_ids_b = batch["input_ids_b"].to(device)
            attention_mask_b = batch["attention_mask_b"].to(device)
            label = batch["label"].to(device)

            score_a = model(input_ids_a, attention_mask_a)
            score_b = model(input_ids_b, attention_mask_b)

            pred = (score_a > score_b).long()
            correct += (pred == label).sum().item()
            total += label.numel()

    acc = correct / max(total, 1)
    print(f"Preference accuracy: {acc:.3f}")
    print("Random baseline: 0.500")


if __name__ == "__main__":
    main()
