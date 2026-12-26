import argparse

import torch

from minigpt.model import GPT, Config
from minigpt.tokenizer import Tokenizer

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prompt")
    p.add_argument("--tokens", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    saved = torch.load("out/model.pt", map_location="cpu", weights_only=True)
    model = GPT(Config(**saved["config"]))
    model.load_state_dict(saved["weights"])
    tokenizer = Tokenizer.load("out/tokenizer.json")
    ids = torch.tensor([tokenizer.encode(args.prompt)])
    print(tokenizer.decode(model.generate(ids, args.tokens, args.temperature)[0].tolist()))
