"""Getting data into tensors: files, text and images.

Everything here is available both from Python (`from sel.data import ...`) and
inside programs, where paths are relative to the program's file:

    T   = csv("iris.csv")                 -- numeric table (text columns become codes)
    C   = text("shakespeare.txt")         -- character corpus; text(path, "word") for words
    V   = vocab(C)                        -- vocabulary size
    D   = windows(C, 32)                  -- (x, y): 32 tokens and the next 32 tokens
    I   = images("digits/", 28)           -- (x, y): 28x28 pixels in [0, 1], label per subfolder
    Dtr = train(I, 0.8)                   -- deterministic 80/20 split
    Dte = test(I, 0.8)
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .values import DataSet, SelError

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"}


# ---------------------------------------------------------------- data sets with computed rows

class WindowSet(DataSet):
    """Every window of n consecutive tokens and the n tokens one step later.

    Rows are cut from the token stream on demand, so a large corpus is never
    copied into an N x n array.
    """

    def __init__(self, tokens, n: int):
        self.tokens = jnp.asarray(tokens, dtype=jnp.int32)
        self.width = int(n)
        if self.tokens.shape[0] <= n:
            raise SelError(f"the corpus has {self.tokens.shape[0]} tokens; windows of {n} need more")
        self.n = int(self.tokens.shape[0] - n)
        self._arrays = None

    @property
    def arrays(self):
        # materialised only if someone actually reads the rows wholesale
        # (train/test splits stay lazy window sets -- SEL-18)
        if self._arrays is None:
            self._arrays = self.take(jnp.arange(self.n))
        return self._arrays

    def take(self, idx):
        n = self.width

        def one(k):
            x = jax.lax.dynamic_slice(self.tokens, (k,), (n,))
            y = jax.lax.dynamic_slice(self.tokens, (k + 1,), (n,))
            return (x[0], y[0]) if n == 1 else (x, y)

        idx = jnp.asarray(idx)
        if idx.ndim == 0:        # one row, like DataSet.take: chunked full
            return one(idx)      # averages hand indices over one at a time
        return jax.vmap(one)(idx)

    def first(self):
        return tuple(a[0] for a in self.take(jnp.arange(1)))

    def __repr__(self) -> str:
        return f"<{self.n} windows of {self.width} tokens>"


# ---------------------------------------------------------------- corpora

class Corpus:
    """A tokenised text: integer ids plus the vocabulary that decodes them."""

    def __init__(self, tokens: list, level: str):
        self.level = level
        self.vocab = sorted(set(tokens))
        self.index = {t: i for i, t in enumerate(self.vocab)}
        self.ids = np.array([self.index[t] for t in tokens], dtype=np.int32)

    def __len__(self) -> int:
        return len(self.ids)

    def encode(self, text: str) -> np.ndarray:
        toks = list(text) if self.level == "char" else _words(text)
        missing = [t for t in toks if t not in self.index]
        if missing:
            raise SelError(f"not in the vocabulary: {missing[:5]}")
        return np.array([self.index[t] for t in toks], dtype=np.int32)

    def decode(self, ids) -> str:
        toks = [self.vocab[int(i)] for i in np.asarray(ids).ravel()]
        return "".join(toks) if self.level == "char" else " ".join(toks)

    def __repr__(self) -> str:
        return f"<{self.level} corpus: {len(self.ids)} tokens, vocabulary {len(self.vocab)}>"


def _words(text: str) -> list:
    return re.findall(r"\w+|[^\w\s]", text)


# ---------------------------------------------------------------- standard corpora

CORPORA = {
    "tinyshakespeare": {
        "url": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        "sha256": "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
        "about": "1,115,394 characters of Shakespeare (Karpathy's char-rnn data set)",
    },
    "tinystories": {
        # the GPT-4 validation split, pinned to a revision so the checksum holds;
        # 22.5 MB of simple stories: the corpus small models learn coherent
        # English from (Eldan & Li 2023). Stories are separated by <|endoftext|>.
        "url": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/"
               "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStoriesV2-GPT4-valid.txt",
        "sha256": "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d",
        "about": "22,502,601 characters of TinyStories (27,630 stories; Eldan & Li)",
    },
}


def cache_dir() -> Path:
    return Path(os.environ.get("SEL_CACHE", Path.home() / ".cache" / "sel"))


def fetch(name: str) -> Path:
    """Path to a standard corpus, downloading and checking it the first time."""
    import hashlib
    import urllib.request

    if name not in CORPORA:
        raise SelError(f"unknown corpus '{name}'; available: {', '.join(sorted(CORPORA))}")
    spec = CORPORA[name]
    path = cache_dir() / f"{name}.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(spec["url"], timeout=60) as r:
                raw = r.read()
        except Exception as err:
            raise SelError(f"could not download '{name}' from {spec['url']} ({err}); "
                           f"download it yourself and save it as {path}") from None
        if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
            raise SelError(f"'{name}' downloaded, but its checksum is wrong; not using it")
        path.write_bytes(raw)
    return path


def read_corpus(name: str, level: str = "char") -> Corpus:
    """A standard corpus by name, e.g. corpus("tinyshakespeare")."""
    return read_text(fetch(name), level)


def read_text(path, level: str = "char") -> Corpus:
    if level not in ("char", "word"):
        raise SelError('text(path, level): level is "char" or "word"')
    with open(path, encoding="utf-8") as fh:
        raw = fh.read()
    return Corpus(list(raw) if level == "char" else _words(raw), level)


def windows(source, n) -> DataSet:
    """Next-token pairs: (tokens[k : k+n], tokens[k+1 : k+n+1]) for every k."""
    tokens = source.ids if isinstance(source, Corpus) else np.asarray(source)
    return WindowSet(tokens, int(n))


def vocab(c) -> int:
    if not isinstance(c, Corpus):
        raise SelError("vocab(C) takes a corpus made by text(...)")
    return len(c.vocab)


# ---------------------------------------------------------------- tables

def read_csv(path) -> np.ndarray:
    """A numeric table. Text columns become integer category codes (sorted order)."""
    import pandas as pd

    df = pd.read_csv(path)
    cols = []
    for name in df.columns:
        col = df[name]
        if col.dtype.kind in "biuf":
            cols.append(col.to_numpy(dtype=np.float64))
        else:
            cats = sorted(col.astype(str).unique())
            lookup = {c: i for i, c in enumerate(cats)}
            cols.append(col.astype(str).map(lookup).to_numpy(dtype=np.float64))
    return np.stack(cols, axis=1)


def read_npz(path, key=None):
    with np.load(path) as z:
        if key is not None:
            return z[key]
        if len(z.files) != 1:
            raise SelError(f"{path} holds {z.files}; say which: npz(path, \"name\")")
        return z[z.files[0]]


# ---------------------------------------------------------------- images

def read_images(path, size=None, mode=None) -> DataSet:
    """Images from a folder. Subfolders are classes (labels 0, 1, ... in sorted order);
    a folder of images alone gets label 0. Pixels are scaled to [0, 1]."""
    from PIL import Image

    root = Path(path)
    if not root.is_dir():
        raise SelError(f"images(path): {path} is not a folder")
    subdirs = sorted(d for d in root.iterdir() if d.is_dir())
    groups = [(i, d) for i, d in enumerate(subdirs)] if subdirs else [(0, root)]
    files = [(label, f) for label, d in groups for f in sorted(d.iterdir())
             if f.suffix.lower() in IMAGE_EXTENSIONS]
    if not files:
        raise SelError(f"no images found in {path}")
    imgs = [Image.open(f) for _, f in files]
    if mode is None:
        mode = "gray" if all(im.mode in ("L", "1", "I", "I;16") for im in imgs) else "rgb"
    if mode not in ("gray", "rgb"):
        raise SelError('images(path, size, mode): mode is "gray" or "rgb"')
    if size is None:
        size = imgs[0].size
    elif isinstance(size, (int, float)):
        size = (int(size), int(size))
    out = []
    for im in imgs:
        im = im.convert("L" if mode == "gray" else "RGB")
        if im.size != tuple(size):
            im = im.resize(tuple(size), Image.BILINEAR)
        out.append(np.asarray(im, dtype=np.float64) / 255.0)
    ds = DataSet(np.stack(out), np.array([label for label, _ in files], dtype=np.int32))
    ds.classes = [d.name for d in subdirs] if subdirs else [root.name]
    return ds


# ---------------------------------------------------------------- reshaping and splitting

def onehot(i, k):
    return jax.nn.one_hot(jnp.asarray(i).astype(jnp.int32), int(k))


def flat(x):
    return jnp.ravel(jnp.asarray(x))


def standard(x):
    """Each column to mean 0, standard deviation 1."""
    x = jnp.asarray(x, dtype=jnp.float64)
    sd = jnp.std(x, axis=0)
    return (x - jnp.mean(x, axis=0)) / jnp.where(sd > 0, sd, 1.0)


def _split(d, frac, part: str, seed: int = 0):
    frac = float(frac)
    if not 0 < frac < 1:
        raise SelError("train(D, f) / test(D, f): f is the training fraction, between 0 and 1")
    n = d.n if isinstance(d, DataSet) else int(np.shape(d)[0])
    cut = int(round(frac * n))
    if isinstance(d, WindowSet):
        # overlapping windows leak under a shuffled split: nearly every target
        # of a test window also sits inside some training window (SEL-7).
        # Split the token stream contiguously instead, and drop the training
        # windows that would straddle the cut. The part is again a window set
        # over its slice of the stream, so splitting it again stays contiguous
        # instead of shuffling overlapping rows (SEL-18)
        toks = d.tokens[:cut] if part == "train" else d.tokens[cut:]
        if toks.shape[0] > d.width:
            return WindowSet(toks, d.width)
        idx = np.arange(0, max(cut - d.width, 0)) if part == "train" else np.arange(cut, n)
        return DataSet(*d.take(jnp.asarray(idx)))
    order = np.random.default_rng(seed).permutation(n)
    idx = order[:cut] if part == "train" else order[cut:]
    if isinstance(d, DataSet):
        return DataSet(*(np.asarray(a)[idx] for a in d.arrays))
    return jnp.asarray(np.asarray(d)[idx])


def train(d, frac):
    return _split(d, frac, "train")


def test(d, frac):
    return _split(d, frac, "test")


def inputs(d):
    return _column(d, 0)


def targets(d):
    return _column(d, -1)


def _column(d, k):
    if not isinstance(d, DataSet) or isinstance(d, WindowSet):
        raise SelError("inputs/targets take a data set such as data(X, Y) or images(...)")
    return d.arrays[k]


def rows(d) -> int:
    return d.n if isinstance(d, DataSet) else int(np.shape(d)[0])


def classes(d) -> int:
    y = targets(d)
    return int(np.max(np.asarray(y))) + 1


def column(a, j):
    return jnp.asarray(a)[:, int(j)]


# ---------------------------------------------------------------- program builtins

def resolve(ev, path: str) -> str:
    base = getattr(ev.prog, "base_dir", None)
    if base and not os.path.isabs(path):
        return os.path.join(base, path)
    return path


PATH_LOADERS = {"csv": read_csv, "npz": read_npz, "text": read_text, "images": read_images}
FUNCTIONS = {"corpus": read_corpus, "windows": windows, "vocab": vocab, "onehot": onehot, "flat": flat,
             "standard": standard, "train": train, "test": test, "inputs": inputs,
             "targets": targets, "rows": rows, "classes": classes, "column": column}
