"""
tokenizer.py - turns text into numbers and numbers back into text.

A neural network can only work with numbers, so the first job of any LLM
is "tokenization". Real LLMs (GPT, Claude, Llama) split text into sub-word
pieces like "play" + "ing". To keep things simple we use the smallest
possible token: ONE CHARACTER.

Example:
    vocab  = [' ', 'a', 'c', 't']
    encode("cat") -> [2, 1, 3]
    decode([2, 1, 3]) -> "cat"
"""

import json


class CharTokenizer:
    def __init__(self, chars):
        # Sort so the same text always produces the same ids.
        self.chars = sorted(set(chars))
        self.vocab_size = len(self.chars)
        # stoi = "string to integer", itos = "integer to string"
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        """Build the vocabulary from every unique character in the text."""
        return cls(text)

    def encode(self, text):
        """'hi' -> [ids]. Unknown characters are skipped."""
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids):
        """[ids] -> 'hi'"""
        return "".join(self.itos[i] for i in ids)

    def to_dict(self):
        return {"chars": self.chars}

    @classmethod
    def from_dict(cls, d):
        return cls(d["chars"])


if __name__ == "__main__":
    # Quick demo:  python tokenizer.py
    tok = CharTokenizer.from_text("hello world")
    print("Vocabulary:", tok.chars)
    ids = tok.encode("hello")
    print("encode('hello') ->", ids)
    print("decode(ids)     ->", tok.decode(ids))
    print(json.dumps(tok.to_dict()))
