import numpy as np
import torch

from minigpt.model import GPT, Config
from minigpt.numpy_model import NumpyGPT, export
from minigpt.tokenizer import Tokenizer

SMALL = Config(vocab=64, context=16, layers=2, heads=2, width=32, dropout=0.0)


def test_tokenizer_round_trip():
    t = Tokenizer.train("the cat sat on the mat. the cat ran." * 20, 280)
    for text in ("the cat sat", "unseen words 123!\n\n  tabs\t", "سلام 👋"):
        assert t.decode(t.encode(text)) == text
    assert len(t.encode("the cat")) < len("the cat")


def test_model_cannot_see_the_future():
    torch.manual_seed(0)
    model = GPT(SMALL).eval()
    a = torch.randint(64, (1, 16))
    b = a.clone()
    b[0, 10:] = torch.randint(64, (6,))
    assert torch.allclose(model(a)[0][0, :10], model(b)[0][0, :10], atol=1e-5)


def test_cache_gives_the_same_result():
    torch.manual_seed(0)
    model = GPT(SMALL).eval()
    ids = torch.randint(64, (1, 12))
    full = model(ids)[0]
    cache, steps = None, []
    for i in range(12):
        logits, _, cache = model(ids[:, i:i + 1], cache=cache)
        steps.append(logits)
    assert torch.allclose(full, torch.cat(steps, 1), atol=1e-4)


def test_generation_runs_past_the_context():
    assert GPT(SMALL).generate(torch.zeros(1, 1, dtype=torch.long), 40).shape == (1, 41)


def test_model_can_learn():
    torch.manual_seed(0)
    model = GPT(SMALL)
    ids = torch.randint(64, (4, 17))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(150):
        loss = model(ids[:, :-1], ids[:, 1:])[1]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.2


def test_numpy_version_matches_pytorch(tmp_path):
    torch.manual_seed(0)
    model = GPT(SMALL).eval()
    export(model, tmp_path / "m.npz")
    light = NumpyGPT(tmp_path / "m.npz")
    ids = torch.randint(64, (12,))
    expected = model(ids[None])[0][0].detach().numpy()
    whole, _ = light.logits(ids.tolist())
    first, cache = light.logits(ids[:7].tolist())
    rest, _ = light.logits(ids[7:].tolist(), cache)
    assert np.allclose(whole, expected, atol=5e-3)
    assert np.allclose(np.concatenate([first, rest]), expected, atol=5e-3)
