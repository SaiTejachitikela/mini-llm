# Mini-LLM: Build a Tiny GPT From Scratch

A small, fully working **GPT-style language model** written in ~400 lines of Python (lots of comments) with PyTorch.
It learns to write English-like text by reading a short story collection, and it runs on a normal laptop in about **30 seconds**.

> New to LLMs? Read **[LLM_GUIDE.md](LLM_GUIDE.md)** first. It explains every concept used here in plain language.

```
$ python generate.py --prompt "Mia asked the robot"
Mia asked the robot of the loat stry. It rought opened at was a bright, the righ
stoppley hat couts. The sat said oned in was fore the sund sor a long to the sun."
```

It's not Shakespeare (yet!), but it learned spelling, spacing, punctuation and common words **by itself**, starting from random numbers.
That's the same process that creates ChatGPT and Claude, just much smaller.

---

## 📁 Project structure

```
mini-llm/
├── LLM_GUIDE.md                 # Beginner guide to LLMs (read first!)
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── tokenizer.py                 # Step 1: text ⇄ numbers
├── model.py                     # Step 2: the Transformer (GPT) neural network
├── train.py                     # Step 3: teach the model to predict the next character
├── generate.py                  # Step 4: use the trained model to write text
└── data/
    ├── input.txt                # Small training text (short stories)
    └── download_shakespeare.py  # Optional: bigger dataset for better results
```

---

## 🚀 Quick start

### 1. Requirements
- Python **3.9+**
- About 1 GB of disk space for PyTorch

### 2. Set up

```bash
# go into the project
cd mini-llm

# create an isolated Python environment (recommended)
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# install dependencies
pip install -r requirements.txt
```

### 3. Train the model

```bash
python train.py
```

You'll see something like:

```
Using device: mps
Dataset: 5,740 characters | vocabulary: 49 unique characters
Model parameters: 812,593  (GPT-3 has 175,000,000,000)
step     0 | train loss 4.137 | val loss 4.155 | 1s
step   250 | train loss 2.078 | val loss 2.206 | 7s
step   500 | train loss 1.615 | val loss 2.038 | 12s
step   750 | train loss 1.204 | val loss 1.978 | 17s
step  1000 | train loss 0.863 | val loss 2.022 | 21s

Saved trained model to model.pt
```

**Loss going down = the model is learning.** It saves the trained model to `model.pt`.

### 4. Generate text

```bash
# one-off generation
python generate.py --prompt "The robot"

# more creative / chaotic
python generate.py --prompt "Once upon" --temperature 1.3

# safer / more repetitive
python generate.py --prompt "Once upon" --temperature 0.3

# chat-like loop
python generate.py --interactive
```

---

## 🧠 How it works (step by step)

### Step 1: Tokenizer (`tokenizer.py`)

The model can only work with numbers, so we give every unique character an ID:

```python
tok = CharTokenizer.from_text("hello world")
tok.encode("hello")          # -> [3, 2, 4, 4, 5]
tok.decode([3, 2, 4, 4, 5])  # -> "hello"
```

Try it: `python tokenizer.py`

Real LLMs use *sub-word* tokens (`"playing"` → `"play" + "ing"`). We use characters to keep it simple.

### Step 2: The model (`model.py`)

```
token ids ──► Token Embedding + Position Embedding     (each char becomes a vector of 128 numbers)
                         │
                ┌────────▼────────┐
                │ Transformer      │   × 4 layers
                │  • Self-Attention│   ← tokens look at earlier tokens
                │  • Feed-Forward  │   ← each token "thinks"
                └────────┬────────┘
                         │
                  LayerNorm → Linear                    (a score for each of the 49 characters)
                         │
                      softmax                           (probability of each next character)
```

| Class | What it does |
|---|---|
| `SelfAttentionHead` | Computes Query, Key, Value. Lets each character decide which earlier characters matter. Uses a **causal mask** so it can't see the future. |
| `MultiHeadAttention` | 4 attention heads in parallel. Each learns a different kind of pattern. |
| `FeedForward` | A small neural network applied to each position. |
| `Block` | Attention + FeedForward + residual connections + LayerNorm = one Transformer layer. |
| `TinyGPT` | Puts it all together and adds a `generate()` method. |

### Step 3: Training (`train.py`)

1. Read `data/input.txt` and turn it into numbers.
2. Split it: **90% train**, **10% validation** (for checking that the model learns rather than memorizes).
3. Repeat 1000 times:
   - Grab 32 random chunks of 64 characters (`x`) and the same chunks shifted by one (`y`, the "next character" answers).
     ```
     x = "The robot sa"
     y = "he robot sai"
     ```
   - **Forward pass**: the model predicts and the loss measures how wrong it was.
   - **Backward pass**: `loss.backward()` works out how to adjust every parameter.
   - **Optimizer step**: `AdamW` updates the 812k parameters a tiny bit.
4. Save the weights, tokenizer and config to `model.pt`.

### Step 4: Generation (`generate.py`)

```
"The robot" → model → probabilities for the next char → sample "s" → "The robots"
"The robots" → model → ... → sample " " → "The robots "
... repeat 300 times
```

- **`--temperature`** controls randomness (low = safe, high = creative).
- **`--top_k`** samples only from the k most likely characters.

---

## 🔬 Experiments to try

| Experiment | Command | What you'll learn |
|---|---|---|
| See overfitting | `python train.py --steps 3000` | Train loss keeps falling but **val loss rises**: the model starts *memorizing* the stories word for word. |
| Bigger model | `python train.py --n_layer 6 --n_embd 192` | More parameters = more capacity (and more overfitting on small data). |
| Tiny model | `python train.py --n_layer 1 --n_embd 32` | Watch the quality drop. |
| Longer memory | `python train.py --block_size 128` | The model can look further back. |
| Your own text | Put any `.txt` in `data/` and run `python train.py --data data/yourfile.txt` | It learns *your* style. |
| **Shakespeare** | `python data/download_shakespeare.py`<br>`python train.py --data data/shakespeare.txt --steps 5000`<br>`python generate.py --prompt "ROMEO:"` | With 1 MB of text the results look like real (fake) Shakespeare. |

All training options: `python train.py --help`

---

## 📏 Our model vs. real LLMs

| | Mini-LLM (this repo) | GPT-3 |
|---|---|---|
| Parameters | 0.8 million | 175 billion |
| Training data | 5.7 thousand characters | ~300 billion tokens |
| Context window | 64 characters | 2,048 tokens |
| Layers | 4 | 96 |
| Training time | ~30 seconds on a laptop | Weeks on thousands of GPUs |
| **Architecture** | **Transformer decoder** | **Transformer decoder (same idea!)** |

---

## 📤 Push this project to GitHub

1. Create an **empty** repository on GitHub named `mini-llm` (don't add a README, because we already have one).
2. Then run:

```bash
cd mini-llm
git remote add origin https://github.com/<your-username>/mini-llm.git
git branch -M main
git push -u origin main
```

The `.gitignore` already excludes `.venv/`, `model.pt` (the trained weights) and caches, so only the source code gets pushed.
Anyone who clones the repo can recreate the model with `python train.py`.

---

## 🙏 Credits

Inspired by Andrej Karpathy's *"Let's build GPT"* lecture and the *"Attention Is All You Need"* paper (Vaswani et al., 2017).
