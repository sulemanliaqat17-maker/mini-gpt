import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from minigpt.numpy_model import NumpyGPT  # noqa: E402
from minigpt.tokenizer import Tokenizer  # noqa: E402

st.set_page_config(page_title="Mini GPT", page_icon="✨")


@st.cache_resource
def load():
    return NumpyGPT(ROOT / "out/model.npz"), Tokenizer.load(ROOT / "out/tokenizer.json")


model, tokenizer = load()
results = json.loads((ROOT / "out/results.json").read_text())
st.title("Mini GPT")
st.write("A language model I built from scratch and trained in under three minutes. It writes text that looks like Python "
         "documentation. It has learned the style and not the meaning, so expect convincing nonsense.")
prompt = st.text_input("Start it off", "Return a list of", max_chars=200)
left, right = st.columns(2)
temperature = left.slider("Creativity", 0.2, 1.5, 0.5, 0.1)
count = right.slider("Length in tokens", 20, 200, 80, 10)
st.session_state.setdefault("seed", 0)
if st.button("Write again", type="primary"):
    st.session_state.seed += 1
ids = tokenizer.encode(prompt)
if ids:
    with st.container(border=True):
        box = st.empty()
        for ids in model.stream(ids, count, temperature, seed=st.session_state.seed):
            box.text(tokenizer.decode(ids))
    with st.expander("How it reads your text"):
        st.write("It never sees words, only these pieces:")
        st.code(" | ".join(tokenizer.decode([i]) for i in tokenizer.encode(prompt)), language=None)
else:
    st.info("Type a word or two to begin.")
a, b, c = st.columns(3)
a.metric("Parameters", f"{results['parameters']:,}")
b.metric("Perplexity", results["perplexity"], help="Lower is better")
c.metric("Simple baseline", results["bigram_perplexity"])
st.caption("Built by Muhammad Suleman. [Code and results](https://github.com/sulemanliaqat17-maker/mini-gpt)")
