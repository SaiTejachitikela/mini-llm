"""
generate.py - use a trained model to write text.

Usage:
    python generate.py --prompt "The robot"
    python generate.py --prompt "Once upon" --length 400 --temperature 1.2
    python generate.py --interactive          # type prompts in a loop
"""

import argparse

import torch

from model import TinyGPT
from tokenizer import CharTokenizer
from train import get_device


def load_model(path, device):
    ckpt = torch.load(path, map_location=device)
    tok = CharTokenizer.from_dict(ckpt["tokenizer"])
    model = TinyGPT(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, tok


def complete(model, tok, prompt, length, temperature, top_k, device):
    ids = tok.encode(prompt) or [0]   # fall back to first token if prompt has no known chars
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=length, temperature=temperature, top_k=top_k)
    return tok.decode(out[0].tolist())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="model.pt")
    p.add_argument("--prompt", default="The ")
    p.add_argument("--length", type=int, default=300, help="how many characters to generate")
    p.add_argument("--temperature", type=float, default=0.8,
                   help="low (0.3) = safe & repetitive, high (1.5) = creative & chaotic")
    p.add_argument("--top_k", type=int, default=10, help="only sample from the k most likely tokens")
    p.add_argument("--interactive", action="store_true")
    args = p.parse_args()

    device = get_device()
    try:
        model, tok = load_model(args.model, device)
    except FileNotFoundError:
        raise SystemExit(f"No model found at '{args.model}'. Run `python train.py` first.")

    if not args.interactive:
        print(complete(model, tok, args.prompt, args.length, args.temperature, args.top_k, device))
        return

    print("Interactive mode. Type a prompt and press Enter (Ctrl+C or 'quit' to exit).")
    while True:
        try:
            prompt = input("\nYou> ")
        except (KeyboardInterrupt, EOFError):
            break
        if prompt.strip().lower() in {"quit", "exit"}:
            break
        print("\nTinyGPT> " + complete(model, tok, prompt, args.length, args.temperature, args.top_k, device))


if __name__ == "__main__":
    main()
