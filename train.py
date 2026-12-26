import argparse
import json
import math
import time
from pathlib import Path

import torch

from minigpt.data import load
from minigpt.model import GPT, Config
from minigpt.numpy_model import export
from minigpt.tokenizer import Tokenizer


def batches(data, context, size, generator):
    starts = torch.randint(len(data) - context - 1, (size,), generator=generator)
    x = torch.stack([data[s:s + context] for s in starts])
    y = torch.stack([data[s + 1:s + context + 1] for s in starts])
    return x, y


@torch.no_grad()
def evaluate(model, data, device):
    """Loss over the whole validation set, in fixed windows."""
    model.eval()
    c = model.config.context
    windows = torch.stack([data[i:i + c + 1] for i in range(0, len(data) - c - 1, c)])
    losses = [model(w[:, :-1].to(device), w[:, 1:].to(device))[1].item() * len(w) for w in windows.split(64)]
    model.train()
    return sum(losses) / len(windows)


def bigram_loss(train, valid, vocab):
    """Baseline that only looks at the previous token."""
    counts = torch.full((vocab, vocab), 0.05)
    counts.index_put_((train[:-1], train[1:]), torch.ones(len(train) - 1), accumulate=True)
    return -(counts / counts.sum(1, keepdim=True)).log()[valid[:-1], valid[1:]].mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--vocab", type=int, default=1024)
    p.add_argument("--out", default="out")
    args = p.parse_args()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    train_text, valid_text = load()
    tokenizer = Tokenizer.train(train_text[:400_000], args.vocab)
    tokenizer.save(out / "tokenizer.json")
    train = torch.tensor(tokenizer.encode(train_text))
    valid = torch.tensor(tokenizer.encode(valid_text))
    print(f"{len(train):,} training tokens, {len(valid):,} validation tokens, on {device}")

    model = GPT(Config(vocab=tokenizer.size)).to(device)
    size = sum(t.numel() for t in model.parameters())
    baseline = bigram_loss(train, valid, tokenizer.size)
    print(f"{size:,} parameters, bigram baseline loss {baseline:.3f}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.05)
    generator, history, started, best = torch.Generator().manual_seed(0), [], time.time(), math.inf
    for step in range(1, args.steps + 1):
        warm = min(1.0, step / 100)
        rate = 1e-3 * warm * (0.1 + 0.45 * (1 + math.cos(math.pi * step / args.steps)))
        for group in optimizer.param_groups:
            group["lr"] = rate
        x, y = batches(train, model.config.context, args.batch, generator)
        loss = model(x.to(device), y.to(device))[1]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % max(1, args.steps // 6) == 0:
            current = evaluate(model, valid, device)
            history.append([step, round(loss.item(), 3), round(current, 3)])
            print(f"step {step:5}  train {loss.item():.3f}  validation {current:.3f}  {time.time() - started:.0f}s", flush=True)
            if current < best:
                best = current
                torch.save({"config": vars(model.config), "weights": model.state_dict()}, out / "model.pt")
                export(model, out / "model.npz")
    result = {"parameters": size, "steps": args.steps, "bigram_loss": round(baseline, 3),
              "validation_loss": round(best, 3), "bigram_perplexity": round(math.exp(baseline), 1),
              "perplexity": round(math.exp(best), 1), "seconds": round(time.time() - started), "history": history}
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
