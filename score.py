import argparse
import torch
from transformers import AutoTokenizer

from model import RewardModel


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True)
    p.add_argument("--model_name", default="distilroberta-base")
    p.add_argument("--prompt", required=True)
    p.add_argument("--response", required=True)
    p.add_argument("--max_len", type=int, default=256)
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    text = f"Prompt: {args.prompt}\nResponse: {args.response}"
    enc = tokenizer(
        text,
        max_length=args.max_len,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )

    model = RewardModel(args.model_name)
    model.load_state_dict(
        torch.load(f"{args.model_dir}/pytorch_model.bin", map_location=device)
    )
    model.to(device)
    model.eval()

    with torch.no_grad():
        score = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))

    print(f"Reward score: {float(score.item()):.4f}")


if __name__ == "__main__":
    main()
