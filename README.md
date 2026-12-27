# Mini GPT

<img src="assets/banner.svg" alt="Mini GPT" width="100%">

[![checks](https://github.com/sulemanliaqat17-maker/mini-gpt/actions/workflows/checks.yml/badge.svg)](https://github.com/sulemanliaqat17-maker/mini-gpt/actions/workflows/checks.yml)

A small GPT built from scratch in PyTorch: the tokenizer, the attention, the training loop and fast text generation. No pre-trained weights and no transformer library.

It has 940,800 parameters and trains in under three minutes on a MacBook Air.

**[Try it live](https://sulemanliaqat17-maker-mini-gpt-demoapp-dgsbou.streamlit.app)**. If it is asleep, press the button and give it a minute to wake up.

## Results

Trained on the documentation inside Python's standard library, and scored on files it never saw:

| Model | Loss | Perplexity |
|---|---|---|
| Baseline that looks at one previous token | 4.085 | 59.4 |
| **Mini GPT** | **3.209** | **24.8** |

Lower is better. A perplexity of 24.8 means the model is about as unsure as if it were choosing between 25 equally likely tokens.

A real sample, given "Return the":

```
Return the server reset of the response.

Returns:
    A server response if the response is algo.
```

It has learned how documentation looks. It has not learned to make sense, which is what you should expect at this size.

## What is inside

| Part | Details | Code |
|---|---|---|
| Tokenizer | Byte-pair encoding, 1,024 tokens, works on any language | [`tokenizer.py`](minigpt/tokenizer.py) |
| Model | 4 layers, 4 attention heads, shared input and output weights | [`model.py`](minigpt/model.py) |
| Fast generation | Remembers past keys and values, so each new token is cheap | [`model.py`](minigpt/model.py) |
| Data | Whole files are kept for validation, so no text is shared | [`data.py`](minigpt/data.py) |
| Demo | Runs the trained model with NumPy alone, tested against PyTorch | [`numpy_model.py`](minigpt/numpy_model.py) |
| Training | AdamW, warm-up, cosine decay and gradient clipping | [`train.py`](train.py) |

## Run it

```bash
pip install -r requirements.txt
python train.py --steps 3000
python generate.py "Return the"
streamlit run demo/app.py    # interactive demo
pytest -q
```

It uses an NVIDIA GPU or Apple chip when there is one.

## How I know it is correct

The tests check that:

- the model cannot see future tokens
- generating with the cache gives the same numbers as generating without it
- the tokenizer returns exactly the text it was given, including Urdu and emoji
- the model can memorise a small batch, which catches most training bugs

---

Built by [Muhammad Suleman](https://github.com/sulemanliaqat17-maker). [See more of my work](https://muhammad-suleman-ai.vercel.app).
