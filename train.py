import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import PreferenceDataset
from model import RewardModel
from losses import bradley_terry_loss, hinge_loss
from utils import set_seed, ensure_dir


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train_path", required=True)
    p.add_argument("--val_path", required=True)
    p.add_argument("--model_name", default="distilroberta-base")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument(
        "--loss_type", choices=["bradley_terry", "hinge"], default="bradley_terry"
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_dir", default="checkpoints/latest")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_ds = PreferenceDataset(args.train_path, args.model_name, args.max_len)
    val_ds = PreferenceDataset(args.val_path, args.model_name, args.max_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    model = RewardModel(args.model_name).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for batch in pbar:
            input_ids_a = batch["input_ids_a"].to(device)
            attention_mask_a = batch["attention_mask_a"].to(device)
            input_ids_b = batch["input_ids_b"].to(device)
            attention_mask_b = batch["attention_mask_b"].to(device)
            label = batch["label"].float().to(device)

            score_a = model(input_ids_a, attention_mask_a)
            score_b = model(input_ids_b, attention_mask_b)

            if args.loss_type == "hinge":
                loss = hinge_loss(score_a, score_b, label)
            else:
                loss = bradley_terry_loss(score_a, score_b, label)

            optim.zero_grad()
            loss.backward()
            optim.step()
            pbar.set_postfix(loss=float(loss))

        # simple validation accuracy
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in val_loader:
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
        print(f"Val preference accuracy: {acc:.3f}")

    ensure_dir(args.save_dir)
    torch.save(model.state_dict(), f"{args.save_dir}/pytorch_model.bin")
    print(f"Saved model to {args.save_dir}")


if __name__ == "__main__":
    main()
