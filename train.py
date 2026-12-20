"""
train.py - teach TinyGPT to predict the next character.

Usage:
    python train.py                      # trains on data/input.txt
    python train.py --steps 3000         # train longer for better results
    python train.py --data my_book.txt   # train on your own text

The whole idea of LLM training in one sentence:
    show the model some text, ask it to guess the next token at every
    position, measure how wrong it was (loss), nudge the weights to be
    a little less wrong, repeat thousands of times.
"""

import argparse
import time

import torch

from model import TinyGPT
from tokenizer import CharTokenizer


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():   # Apple Silicon GPU
        return "mps"
    return "cpu"


def get_batch(data, block_size, batch_size, device):
    """Pick random chunks of text. Input x = chunk, target y = same chunk shifted by 1.

    Example with block_size=5 and text "hello world":
        x = "hello"
        y = "ello "   <- at each position, y holds the character that comes NEXT
    """
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, args, device, iters=50):
    model.eval()
    out = {}
    for name, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(iters)
        for k in range(iters):
            x, y = get_batch(data, args.block_size, args.batch_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/input.txt")
    p.add_argument("--out", default="model.pt")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--block_size", type=int, default=64, help="context length (characters)")
    p.add_argument("--n_embd", type=int, default=128)
    p.add_argument("--n_head", type=int, default=4)
    p.add_argument("--n_layer", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    # 1. Load text and build tokenizer
    with open(args.data, encoding="utf-8") as f:
        text = f.read()
    tok = CharTokenizer.from_text(text)
    print(f"Dataset: {len(text):,} characters | vocabulary: {tok.vocab_size} unique characters")

    # 2. Turn ALL text into numbers, split 90% train / 10% validation
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    # 3. Build the model
    model = TinyGPT(
        vocab_size=tok.vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}  (GPT-3 has 175,000,000,000)")

    # 4. The optimizer decides HOW to nudge the weights after each step
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # 5. Training loop
    start = time.time()
    for step in range(args.steps + 1):
        if step % args.eval_every == 0:
            losses = estimate_loss(model, train_data, val_data, args, device)
            print(
                f"step {step:5d} | train loss {losses['train']:.3f} | "
                f"val loss {losses['val']:.3f} | {time.time() - start:.0f}s"
            )

        x, y = get_batch(train_data, args.block_size, args.batch_size, device)
        _, loss = model(x, y)           # forward pass: make predictions, compute loss
        optimizer.zero_grad()
        loss.backward()                 # backward pass: compute how each weight affected the loss
        optimizer.step()                # update weights

    # 6. Save everything needed to generate text later
    torch.save(
        {
            "model_state": model.state_dict(),
            "tokenizer": tok.to_dict(),
            "config": {
                "vocab_size": tok.vocab_size,
                "block_size": args.block_size,
                "n_embd": args.n_embd,
                "n_head": args.n_head,
                "n_layer": args.n_layer,
                "dropout": args.dropout,
            },
        },
        args.out,
    )
    print(f"\nSaved trained model to {args.out}")

    # 7. Show a quick sample
    model.eval()
    start_ids = torch.tensor([tok.encode("The ")], dtype=torch.long, device=device)
    sample = model.generate(start_ids, max_new_tokens=200, temperature=0.8, top_k=10)
    print("\n--- Sample ---")
    print(tok.decode(sample[0].tolist()))


if __name__ == "__main__":
    main()
