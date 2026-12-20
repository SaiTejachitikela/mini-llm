"""
Optional: download "Tiny Shakespeare" (~1 MB, public domain) for better results.

    python data/download_shakespeare.py
    python train.py --data data/shakespeare.txt --steps 5000
"""

import os
import urllib.request

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
OUT = os.path.join(os.path.dirname(__file__), "shakespeare.txt")

if __name__ == "__main__":
    print(f"Downloading {URL} ...")
    urllib.request.urlretrieve(URL, OUT)
    print(f"Saved to {OUT} ({os.path.getsize(OUT):,} bytes)")
