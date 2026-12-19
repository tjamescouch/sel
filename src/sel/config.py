"""Sidecar configuration: `prog.sel` + `prog.sel.yaml`.

The `.sel` file states the problem (and may carry its own `via` lines); the
sidecar overrides how selections are solved, by name, without the program
ever referencing it. Precedence, each level beating the ones below:

    run(name, via="...")        explicit in the call
    prog.sel.yaml               the sidecar, found next to the file
    fit via ...                 the strategy line in the program
    solver defaults

A witness records when its strategy came from the sidecar (`via_origin`).

The file is parsed by a strict YAML subset, so sel needs no YAML
dependency: full-line `#` comments, `key: value` scalars, and one level of
nesting under a bare `key:`. Every such file is ordinary YAML; anything
fancier (lists, deeper nesting, anchors, inline comments) is rejected with
a pointed error.

    # prog.sel.yaml
    fit:
      via: adam(1e-3, 350) batch 64 measure 1024
    seed: 0
    chunk: 128

Top-level keys are selection names (each a block with a `via` entry) or the
program-wide settings:

    seed: 0            the random seed
    chunk: 128         rows per chunk when large data sets are averaged (the
                       SEL_CHUNK environment variable's scope-limited twin)
    dtype: f32         this program's working precision, f32 or f64, whatever
                       the rest of the process uses (SEL_F32's twin)
    certify: f64       with dtype f32: solve in float32, then measure the
                       returned point once in float64 and judge it there
"""
from __future__ import annotations

from .values import SelError

SETTINGS = {"seed", "chunk"}
CHOICES = {"dtype": ("f32", "f64"), "certify": ("f64",)}


def _value(raw: str, where: str):
    raw = raw.strip()
    if raw.startswith(("[", "{")):
        raise SelError(f"{where}: lists and inline maps are not part of the config subset")
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"":
        return raw[1:-1]
    low = raw.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def parse_sidecar(text: str, path: str = "config") -> dict:
    """The strict YAML subset: scalars at the top level, one nested block level."""
    out: dict = {}
    block: dict | None = None
    for lineno, line in enumerate(text.splitlines(), 1):
        where = f"{path}:{lineno}"
        if "\t" in line:
            raise SelError(f"{where}: use spaces, not tabs")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        key, sep, rest = line.strip().partition(":")
        if not sep or not key or " " in key:
            raise SelError(f"{where}: expected `key: value` or `key:`")
        if indent == 0:
            if rest.strip():
                out[key] = _value(rest, where)
                block = None
            else:
                block = out[key] = {}
        elif block is not None:
            if not rest.strip():
                raise SelError(f"{where}: only one level of nesting is supported")
            block[key.strip()] = _value(rest, where)
        else:
            raise SelError(f"{where}: indented line without a `key:` block above it")
    return out


def resolve(cfg: dict, selections: list, strategies: list, path: str) -> dict:
    """Validate a parsed sidecar against the program's structure and normalise
    it to {"via": {name: via_string}, "seed": ..., "chunk": ..., "path": ...}.
    Names the config uses must exist in the program: silence is how config
    files rot, so drift is a hard error."""
    known = sorted(set(selections) | set(strategies))
    out: dict = {"via": {}, "path": path}
    for key, val in cfg.items():
        if key in CHOICES:
            if val not in CHOICES[key]:
                raise SelError(f"{path}: {key} must be {' or '.join(CHOICES[key])}, got {val!r}")
            out[key] = val
            continue
        if key in SETTINGS:
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                raise SelError(f"{path}: {key} must be a non-negative integer, got {val!r}")
            out[key] = val
            continue
        if not isinstance(val, dict):
            raise SelError(f"{path}: '{key}' is not a setting ({', '.join(sorted(SETTINGS | set(CHOICES)))}) "
                           "-- a selection's block needs a `via:` entry on the next line")
        if key not in known:
            raise SelError(f"{path}: the program has no selection '{key}'"
                           + (f"; its selections are: {', '.join(known)}" if known else ""))
        extra = set(val) - {"via"}
        if extra:
            raise SelError(f"{path}: '{key}' has unknown entries {sorted(extra)}; "
                           "a selection's block takes only `via`")
        if "via" not in val or not isinstance(val["via"], str) or not val["via"].strip():
            raise SelError(f"{path}: '{key}' needs `via: <strategy>`, "
                           'e.g. via: adam(1e-3, 500) batch 64')
        out["via"][key] = val["via"].strip()
    if "certify" in out and out.get("dtype") != "f32":
        raise SelError(f"{path}: certify: f64 checks a float32 solve in float64, so it "
                       "needs dtype: f32 beside it")
    return out


def scaffold(path, stmts) -> str:
    """A sidecar scaffold extracted from a program's own strategy lines, so a
    config is born matching the file's structure (tier 2 -> tier 3 is: run
    this, then delete the via lines from the .sel if you want them gone)."""
    from . import nodes as N
    from .printer import to_ascii

    lines = [f"# {path}.yaml -- solver settings for {path}; the program never sees this file.",
             "# A `via` here overrides the via line in the file; run(via=...) beats both."]
    found = False
    for s in stmts:
        if isinstance(s, N.Strategy):
            found = True
            lines += [f"{s.target}:", f"  via: {to_ascii([s]).split(' via ', 1)[1]}"]
    if not found:
        lines.append("# (the program has no via lines; name its selections here)")
    lines += ["", "# seed: 0", "# chunk: 4096   # rows per chunk when averaging large data sets"]
    return "\n".join(lines) + "\n"
