"""Paged >= 2^31-token WindowSet / Windows and streaming character corpora.

Under SEL_F32=1 (jax_enable_x64=False), JAX integers are signed 32-bit int32
(max 2,147,483,647), so a 2.23+ GB character stream such as TinyStories
(2,227,753,162 training characters) overflows 1-D randint and dynamic_slice.
Streams of 2^31 or more tokens are partitioned into 2^30-token overlapping
slabs and sampled via 32-bit-safe (page, offset) pairs, while streams below
2^31 keep the unpaged 1-D path unchanged.
"""
import os
import subprocess
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import sel  # noqa: E402
import sel.data as sdata  # noqa: E402
from sel import Program, SelError  # noqa: E402
from sel._prelude import (  # noqa: E402
    _INT32_LIMIT,
    _WINDOW_PAGE,
    Windows,
    _encode_char_text,
    _sample_rows,
    _stream_char_file,
    split,
)
from sel.compiler import compile_source  # noqa: E402
from sel.data import Corpus, WindowSet, read_text  # noqa: E402


def run_f32(code: str) -> str:
    out = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "SEL_F32": "1"},
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout


def test_paged_windowset_matches_unpaged_across_page_boundaries():
    rng = np.random.default_rng(7)
    toks = rng.integers(0, 65, size=500, dtype=np.uint8)
    plain = WindowSet(toks, 16)
    paged = WindowSet(toks, 16, page_step=64)
    assert not plain.paged
    assert paged.paged and len(paged.pages) == 8

    x0, y0 = plain.arrays
    x1, y1 = paged.arrays
    np.testing.assert_array_equal(np.asarray(x0), np.asarray(x1))
    np.testing.assert_array_equal(np.asarray(y0), np.asarray(y1))

    # Spot-check boundary-straddling single and 2-row takes
    for k in (0, 48, 63, 64, 127, 128, plain.n - 1):
        px, py = plain.take(k)
        qx, qy = paged.take(k)
        np.testing.assert_array_equal(np.asarray(px), np.asarray(qx))
        np.testing.assert_array_equal(np.asarray(py), np.asarray(qy))
    bx0, by0 = plain.take(np.array([63, 64]))
    bx1, by1 = paged.take(np.array([63, 64]))
    np.testing.assert_array_equal(np.asarray(bx0), np.asarray(bx1))
    np.testing.assert_array_equal(np.asarray(by0), np.asarray(by1))


def test_paged_split_preserves_contiguity_without_leakage():
    toks = np.arange(400, dtype=np.int32)
    plain = WindowSet(toks, 12)
    paged = WindowSet(toks, 12, page_step=50)

    tr_p, te_p = sdata.train(plain, 0.75), sdata.test(plain, 0.75)
    tr_q, te_q = sdata.train(paged, 0.75), sdata.test(paged, 0.75)
    np.testing.assert_array_equal(np.asarray(tr_p.arrays[0]), np.asarray(tr_q.arrays[0]))
    np.testing.assert_array_equal(np.asarray(te_p.arrays[0]), np.asarray(te_q.arrays[0]))

    w_paged = Windows(toks, 12, page_step=50)
    w_tr, w_te = split(w_paged, 0.75, "train"), split(w_paged, 0.75, "test")
    np.testing.assert_array_equal(np.asarray(tr_p.arrays[0]), np.asarray(w_tr.arrays[0]))
    np.testing.assert_array_equal(np.asarray(te_p.arrays[0]), np.asarray(w_te.arrays[0]))


def test_three_billion_row_sampling_stays_int32_safe_in_f32():
    out = run_f32(
        "import jax, numpy as np\n"
        "from types import SimpleNamespace\n"
        "from sel._prelude import _WINDOW_PAGE, _sample_rows\n"
        "N = 3_000_000_000\n"
        "D = SimpleNamespace(n=N, paged=True, page_step=_WINDOW_PAGE)\n"
        "pairs = np.asarray(_sample_rows(D, jax.random.PRNGKey(42), 20000))\n"
        "assert pairs.dtype == np.int32 and pairs.shape == (20000, 2)\n"
        "lin = pairs[:, 0].astype(np.int64) * _WINDOW_PAGE + pairs[:, 1].astype(np.int64)\n"
        "assert lin.min() >= 0 and lin.max() < N\n"
        "rem = N - 2 * _WINDOW_PAGE\n"
        "assert np.all(pairs[pairs[:, 0] == 2, 1] < rem)\n"
        "counts = np.bincount(pairs[:, 0], minlength=3) / len(pairs)\n"
        "expected = np.array([_WINDOW_PAGE / N, _WINDOW_PAGE / N, rem / N])\n"
        "assert np.max(np.abs(counts - expected)) < 0.015, (counts, expected)\n"
        "print('ok_3b', int(lin.max()) > (1 << 31))\n"
    )
    assert "ok_3b True" in out


def test_paged_training_and_full_eval_guard_in_f32():
    out = run_f32(
        "import numpy as np, jax.numpy as jnp\n"
        "from sel import Program, SelError\n"
        "from sel.data import WindowSet\n"
        "from sel._prelude import _WINDOW_PAGE\n"
        "rng = np.random.default_rng(0)\n"
        "toks = rng.integers(0, 8, size=320, dtype=np.uint8)\n"
        "D = WindowSet(toks, 8, page_step=64)\n"
        "src = '''\n"
        "emb(v, d) ? Em[v, d] = \\\\i. Em[i]\n"
        "lin(d, v) ? W[v, d], b[v] = \\\\x. W x + b\n"
        "net = map(emb(8, 12)) >> map(lin(12, 8))\n"
        "loss(x, y) = (+[t] xent((net x)[t], y[t])) / 8\n"
        "fit = @ E[(x, y) ~ D] loss(x, y)\n"
        "fit via adam(0.05, 40) batch 16 measure 64\n"
        "'''\n"
        "w = Program(src, data={'D': D}).run('fit')\n"
        "assert np.isfinite(w.objective) and w.dtype == 'float32'\n"
        "# Virtual >= 2^31 WindowSet refuses un-subsampled full evaluation cleanly\n"
        "big = WindowSet.from_pages([jnp.zeros(32, dtype=jnp.uint8)] * 3, 8,\n"
        "                           total_tokens=2_500_000_000, page_step=_WINDOW_PAGE)\n"
        "try:\n"
        "    Program('v = E[(x, y) ~ D] 1.0', data={'D': big}).eval('v')\n"
        "except SelError as e:\n"
        "    assert '>= 2^31' in str(e)\n"
        "    print('guarded_ok', round(float(w.objective), 3))\n"
    )
    assert "guarded_ok" in out


def test_streaming_char_corpus_matches_list_corpus(tmp_path):
    text_str = "Once upon a time, Lily found a shiny red pebble! " * 200
    c_str = Corpus(text_str, "char")
    c_lst = Corpus(list(text_str), "char")
    assert c_str.vocab == c_lst.vocab
    assert c_str.index == c_lst.index
    np.testing.assert_array_equal(c_str.ids, c_lst.ids)
    assert c_str.decode(c_str.encode("Lily!")) == "Lily!"

    p = tmp_path / "story.txt"
    p.write_text(text_str, encoding="utf-8")
    v_s, i_s, ids_s = _stream_char_file(p)
    assert v_s == c_lst.vocab and i_s == c_lst.index
    np.testing.assert_array_equal(ids_s, c_lst.ids)
    c_disk = read_text(p, "char")
    np.testing.assert_array_equal(c_disk.ids, c_lst.ids)
