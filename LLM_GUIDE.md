# LLMs for Beginners: A Friendly Guide

> No math degree needed. Every idea comes with a simple example.
> When you finish, open the code in this repo. You'll see each idea from this guide in it.

---

## Table of Contents

1. [What is an LLM?](#1-what-is-an-llm)
2. [The one big idea: predict the next word](#2-the-one-big-idea-predict-the-next-word)
3. [Tokens: how computers read text](#3-tokens-how-computers-read-text)
4. [Embeddings: turning words into meaning](#4-embeddings-turning-words-into-meaning)
5. [Neural networks in 2 minutes](#5-neural-networks-in-2-minutes)
6. [The Transformer and attention](#6-the-transformer-and-attention)
7. [How an LLM is trained](#7-how-an-llm-is-trained)
8. [How an LLM generates text](#8-how-an-llm-generates-text)
9. [From "text predictor" to "helpful assistant"](#9-from-text-predictor-to-helpful-assistant)
10. [Important words you will hear](#10-important-words-you-will-hear)
11. [What LLMs are good and bad at](#11-what-llms-are-good-and-bad-at)
12. [How people use LLMs in real apps](#12-how-people-use-llms-in-real-apps)
13. [Your learning roadmap](#13-your-learning-roadmap)

---

## 1. What is an LLM?

**LLM = Large Language Model.**

- **Language**: it works with text (words, sentences, code).
- **Model**: a computer program that learned patterns from examples. Nobody wrote the rules by hand.
- **Large**: it has billions of adjustable numbers (called *parameters*) and was trained on a huge amount of text.

Examples you may know: **ChatGPT (GPT models), Claude, Gemini, Llama, Mistral.**

### Everyday analogy

Think about your phone keyboard. When you type *"I'm on my"* it suggests **"way"**.
That's a tiny language model. An LLM is the same idea, scaled up enormously:

| Phone keyboard | LLM |
|---|---|
| Looks at the last 1–2 words | Looks at thousands of previous words |
| Learned from your texts | Learned from a large share of the public internet, books, code |
| Suggests one word | Can write essays, code, poems, answers |

---

## 2. The one big idea: predict the next word

This is the most important sentence in the whole guide:

> **An LLM is a machine that predicts the next piece of text, over and over.**

Example. Give the model:

```
The cat sat on the ___
```

The model doesn't "know" the answer. It calculates a **probability** for every possible next word:

```
mat     → 41%
floor   → 22%
sofa    → 15%
roof    →  6%
banana  →  0.01%
...
```

It picks one (say **"mat"**), adds it to the text, and repeats:

```
The cat sat on the mat ___      → "and"
The cat sat on the mat and ___  → "purred"
```

So how can "predicting the next word" answer questions or write code?
To predict the next word **well**, the model has to learn grammar, facts, reasoning patterns and style.
Example: to complete *"The capital of France is ___"* correctly, it must have picked up the fact that it's Paris.

---

## 3. Tokens: how computers read text

Computers only understand numbers. So the first step is to cut text into pieces called **tokens**
and give each piece an ID number.

### Three ways to cut text

| Method | "playing" becomes | Pros / cons |
|---|---|---|
| Characters | `p` `l` `a` `y` `i` `n` `g` | Tiny vocabulary, but very long sequences |
| Words | `playing` | Short sequences, but the vocabulary is huge and new words break it |
| **Sub-words** (used by real LLMs) | `play` `ing` | Best of both. Used by GPT, Claude, Llama |

### Example

```
Text:    "I love AI"
Tokens:  ["I", " love", " AI"]
IDs:     [40, 1842, 9552]
```

Rule of thumb: **1 token ≈ ¾ of an English word**, so 100 words ≈ 130 tokens.
This matters because LLM APIs charge per token and have a limit on how many tokens they can read at once.

> **In this project** we use the simplest method: *one character = one token* (see `tokenizer.py`).

---

## 4. Embeddings: turning words into meaning

An ID like `1842` says nothing about meaning. So each token is turned into a **list of numbers**
called a **vector** or **embedding**. Example (real ones have hundreds or thousands of numbers):

```
"king"  → [0.8, 0.3, 0.9, ...]
"queen" → [0.8, 0.9, 0.9, ...]
"apple" → [0.1, 0.5, 0.0, ...]
```

During training, words with similar meanings end up with **similar vectors**.
"king" and "queen" end up close together. "apple" ends up far away.

A famous example of how this works:

```
king − man + woman ≈ queen
```

Think of embeddings as giving every word a **location on a map of meaning**.

> **In this project:** `self.token_embedding` in `model.py`.

---

## 5. Neural networks in 2 minutes

A neural network is a big function with millions of **knobs** (parameters, also called weights).

```
input numbers → [ lots of multiply + add + simple squash steps ] → output numbers
```

**Learning = turning the knobs.**

Analogy: you're tuning an old radio to find a station.
1. Turn the knob a bit.
2. Is the sound clearer or noisier?
3. If clearer, keep going that way. If noisier, turn back.

A neural network does the same thing, but for millions of knobs at once, using math (calculus) to work out which direction to turn each one.
This process is called **gradient descent**, and the step that works out the directions is **backpropagation**.

---

## 6. The Transformer and attention

Almost every modern LLM uses an architecture called the **Transformer** (from the 2017 paper *"Attention Is All You Need"*).
The "T" in GPT stands for Transformer.

### The problem attention solves

Read this sentence:

> *"The **animal** didn't cross the street because **it** was too tired."*

What does **"it"** mean? The animal. Now this one:

> *"The animal didn't cross the **street** because **it** was too wide."*

Now **"it"** means the street! To understand a word, you need to **look at the other words** and decide which ones matter.
That's exactly what **attention** does.

### How attention works (simple version)

Every token asks three questions:

| Vector | Question | Library analogy |
|---|---|---|
| **Query (Q)** | "What am I looking for?" | What you type into the search box |
| **Key (K)** | "What do I contain?" | The title on each book |
| **Value (V)** | "What information do I give?" | The actual content of the book |

1. The word "it" sends out its **Query**.
2. Every other word shows its **Key**.
3. Query × Key = a **relevance score**. "animal" scores high, "the" scores low.
4. "it" collects a mix of the **Values**, weighted by those scores.

Now "it" carries information about "animal". 🎯

### Two more details

- **Multi-head attention**: run several attention "heads" in parallel. One head might track grammar, another might track who-did-what.
- **Causal mask**: when predicting the next word, a token may only look **backwards**. Otherwise it could just peek at the answer.

### One Transformer block

```
        ┌──────────────────────────┐
input → │ Attention  (talk to       │
        │            other tokens)  │
        │ Feed-forward (think       │ → output
        │            alone)         │
        └──────────────────────────┘
```

Stack many blocks (GPT-3 has 96) and you get an LLM.

> **In this project:** `SelfAttentionHead`, `MultiHeadAttention`, `FeedForward`, `Block` in `model.py`.

---

## 7. How an LLM is trained

### Step 1: Collect text
Books, websites, Wikipedia, code. Trillions of tokens for big models. **Ours uses ~5,700 characters.**

### Step 2: Make "fill in the next token" exercises (automatically!)

The text itself is the teacher. Nobody has to label anything. From `"hello"` we get:

```
input: "h"     → answer: "e"
input: "he"    → answer: "l"
input: "hel"   → answer: "l"
input: "hell"  → answer: "o"
```

### Step 3: The training loop

```
repeat millions of times:
    1. take a chunk of text
    2. model guesses the next token at every position
    3. measure how wrong it was        → this number is the LOSS
    4. turn the knobs to reduce loss   → backpropagation + optimizer
```

**Loss** = how surprised the model is by the correct answer. **Lower is better.**
When you run `python train.py` you'll watch it drop:

```
step     0 | train loss 4.137   ← random guessing
step   500 | train loss 1.615   ← learned letters and common words
step  1000 | train loss 0.863   ← learned word patterns
```

### Overfitting (an important lesson!)

We split the data: **90% for training** and **10% for validation** (text the model never trains on).

- If **train loss goes down** and **validation loss also goes down**, the model is learning real patterns. ✅
- If **train loss goes down** but **validation loss goes UP**, the model is **memorizing** instead of learning. ❌

It's like a student who memorizes the answers to last year's exam but can't solve new questions.
Fixes: more data, a smaller model, fewer steps, or *dropout* (randomly switching off parts of the network during training).

---

## 8. How an LLM generates text

Generation is a loop:

```
text = "Once upon"
repeat:
    probabilities = model(text)       # chance of every possible next token
    next = pick one from probabilities
    text = text + next
```

### Temperature: the "creativity dial"

| Temperature | Behavior | Example continuation of "The sky is" |
|---|---|---|
| 0.2 (low) | Safe, predictable, repetitive | "blue. The sky is blue. The sky is blue." |
| 0.8 (medium) | Balanced | "blue and full of soft white clouds." |
| 1.5 (high) | Creative, chaotic | "humming violet secrets to sleepy whales." |

### Top-k

Only choose from the **k** most likely tokens. This stops the model from picking something really unlikely and going off the rails.

> Try both in this project:
> `python generate.py --prompt "The robot" --temperature 0.3`
> `python generate.py --prompt "The robot" --temperature 1.5`

---

## 9. From "text predictor" to "helpful assistant"

A model trained only to predict internet text (a **base model**) isn't a good assistant yet.
If you ask *"What is the capital of France?"* it might continue with *"What is the capital of Germany? What is..."*
because that looks like a quiz page it saw online.

Turning it into an assistant takes extra training stages:

| Stage | What happens | Analogy |
|---|---|---|
| **1. Pre-training** | Predict the next token on huge amounts of text | Reading the whole library |
| **2. Fine-tuning (SFT)** | Train on example conversations: question → good answer | A teacher showing worked examples |
| **3. RLHF / preference training** | Humans (or AI) rank answers; the model learns to prefer the better ones | Getting feedback on your homework |

The result: a model that follows instructions, answers helpfully and declines harmful requests.

---

## 10. Important words you will hear

| Term | Simple meaning | Example |
|---|---|---|
| **Parameters** | The adjustable numbers (knobs) inside the model | Our model: 0.8 million. GPT-3: 175 billion |
| **Token** | A piece of text the model reads | "playing" → "play" + "ing" |
| **Context window** | How many tokens the model can see at once | Ours: 64 characters. Modern LLMs: hundreds of thousands of tokens |
| **Prompt** | The text you give the model | "Write a poem about rain" |
| **Inference** | Using a trained model to produce output | Running `generate.py` |
| **Training** | Adjusting the parameters by learning from data | Running `train.py` |
| **Loss** | How wrong the model's predictions are | Goes from ~4.1 down to ~0.9 here |
| **Epoch / step** | One pass over the data / one update of the weights | `--steps 1000` |
| **Fine-tuning** | Extra training on a smaller, specific dataset | Training a general model on medical notes |
| **Hallucination** | The model confidently says something false | Inventing a book that doesn't exist |
| **Embedding** | A vector of numbers that represents meaning | "king" → [0.8, 0.3, ...] |
| **RAG** | Retrieval-Augmented Generation: look up documents first, then answer using them | A chatbot that searches your company wiki before answering |
| **Agent** | An LLM that can use tools (search, run code, call APIs) in a loop | An assistant that books a meeting for you |
| **Prompt engineering** | Writing prompts carefully to get better answers | Adding "Explain step by step" |

---

## 11. What LLMs are good and bad at

**Good at** ✅
- Writing, summarizing, translating, rewriting text
- Explaining concepts in simple words
- Writing and explaining code
- Brainstorming ideas

**Weak at** ⚠️
- **Facts can be wrong (hallucinations).** They predict *plausible* text, not *verified* text.
- **Knowledge cutoff.** They don't know about events after their training data ends, unless they're given tools like web search.
- **Exact math on big numbers**, unless they use a calculator tool.
- **No real memory between chats**, unless the app adds one.

> Tip: treat an LLM like a very well-read assistant who sometimes misremembers. Check anything important.

---

## 12. How people use LLMs in real apps

You almost never train a big LLM yourself (it costs millions of dollars). Instead:

1. **Call an API**: send a prompt to a hosted model (Claude, GPT, Gemini) and get a reply. This is the most common way.
2. **Run an open model locally**: download Llama, Mistral or similar with tools like Ollama.
3. **Prompt engineering**: give clear instructions, examples and context.
4. **RAG**: connect the model to your own documents.
5. **Fine-tuning**: adapt an existing model to your style or task.
6. **Agents**: let the model use tools to get things done.

**This project** builds a tiny model **from scratch** so you understand what's happening *inside*.
Once you know that, using the big models through an API makes a lot more sense.

---

## 13. Your learning roadmap

1. ✅ Read this guide.
2. ▶️ Run this project (`README.md`) and watch the loss drop.
3. 🔧 Experiment: change `--temperature`, `--n_layer` and `--steps`, or train on your own text.
4. 📚 Watch Andrej Karpathy's *"Let's build GPT: from scratch, in code, spelled out"* on YouTube. This project follows the same ideas.
5. 🌐 Try an LLM API (Anthropic, OpenAI) and build a small chatbot.
6. 🧠 Learn RAG (chat with your PDFs) and agents.
7. 📄 Read *"Attention Is All You Need"* (2017). It'll make sense now!

Happy learning! 🚀
