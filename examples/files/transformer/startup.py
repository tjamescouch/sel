"""Where the SEL transformer's fixed start-up cost goes (tax.py measures
that it exists; this splits it).

    python examples/files/transformer/startup.py [runs]

Each run is a fresh process at one step count. Time is split two ways at
once. By phase, from where the solver is:

    load     sel.load: read, parse, bind
    setup    find the unknowns, their shapes and starting values
    train    the optimizer, its compile included
    measure  compiled evaluations outside the optimizer's loop: the
             full-data objective at the start and at the witness, and the
             gradient at the witness
    witness  everything else in the solve

and within each phase by what JAX was doing, from its own monitoring
events: tracing Python to a jaxpr, lowering it, compiling it in XLA. The
remainder is execution and SEL's own Python. Nested events are counted
once, at the innermost kind.
"""
import importlib
import pathlib
import statistics
import subprocess
import sys
import time

here = pathlib.Path(__file__).parent
KINDS = {"/jax/core/compile/jaxpr_trace_duration": "trace",
         "/jax/core/compile/jaxpr_to_mlir_module_duration": "lower",
         "/jax/core/compile/backend_compile_duration": "compile"}
PHASES = ["load", "setup", "train", "measure", "witness"]
COLS = ["trace", "lower", "compile", "rest"]


def cell(steps: int) -> dict:
    t_import = time.perf_counter()
    import jax
    import sel
    S = importlib.import_module("sel.solvers.solve")
    t_import = time.perf_counter() - t_import

    events, spans, stack = [], [], []

    def on_event(name, secs, **kw):
        if name in KINDS:
            now = time.perf_counter()
            events.append((now - secs, now, KINDS[name]))
    jax.monitoring.register_event_duration_secs_listener(on_event)

    def switch(phase):
        now = time.perf_counter()
        if stack:
            spans.append((stack[-1][1], now, stack[-1][0]))
        return now

    def timed(phase, f):
        def wrapped(*a, **k):
            stack_top = switch(phase)
            if stack:
                stack[-1] = (stack[-1][0], stack_top)
            stack.append((phase, stack_top))
            try:
                return f(*a, **k)
            finally:
                now = switch(None)
                stack.pop()
                if stack:
                    stack[-1] = (stack[-1][0], now)
        return wrapped

    S.setup = timed("setup", S.setup)
    train = timed("train", S.constrained)
    # the optimizer compiles its own step; every other compiled evaluation
    # of the objective goes through maybe_jit
    jit = S.maybe_jit

    def maybe_jit(f):
        g = jit(f)
        return timed("measure", lambda *a, **k: jax.block_until_ready(g(*a, **k)))
    S.maybe_jit, S.constrained = maybe_jit, train

    t0 = time.perf_counter()
    p = timed("load", sel.load)(here / "transformer.sel")
    timed("witness", p.run)("fit", via=f"adam(0.01, {steps}) batch 32")
    total = time.perf_counter() - t0

    # sweep the boundaries; the innermost kind wins where events nest
    rank = {"trace": 1, "lower": 2, "compile": 3}
    out = {(ph, c): 0.0 for ph in PHASES for c in COLS}
    for a, b, ph in spans:
        inside = [(max(a, x), min(b, y), k) for x, y, k in events if y > a and x < b]
        cuts = sorted({a, b, *(x for x, _, _ in inside), *(y for _, y, _ in inside)})
        for lo, hi in zip(cuts, cuts[1:]):
            mid = (lo + hi) / 2
            kinds = [k for x, y, k in inside if x <= mid <= y]
            out[ph, max(kinds, key=rank.get) if kinds else "rest"] += hi - lo
    out["total"], out["import"] = total, t_import
    out["compiles"] = sum(k == "compile" for _, _, k in events)
    return out


def fresh(steps: int) -> dict:
    r = subprocess.run([sys.executable, __file__, "cell", str(steps)],
                       capture_output=True, text=True, check=True)
    return eval(r.stdout.strip().splitlines()[-1], {"__builtins__": {}})


def main(runs: int = 5):
    if not (here / "markov2.txt").exists():
        subprocess.run([sys.executable, str(here / "make_data.py")], check=True)
    for steps in (1, 500):
        rows = [fresh(steps) for _ in range(runs)]
        med = {k: statistics.median(r[k] for r in rows) for k in rows[0]}
        tot = [r["total"] for r in rows]
        print(f"\n{steps} step(s), median of {runs} fresh processes: "
              f"{med['total']:.2f} s [{min(tot):.2f}, {max(tot):.2f}], "
              f"{med['compiles']:.0f} compiles; importing sel, {med['import']:.2f} s, "
              "is extra")
        print(f"{'':9}" + "".join(f"{c:>9}" for c in COLS) + f"{'sum':>9}")
        for ph in PHASES:
            v = [med[ph, c] for c in COLS]
            print(f"{ph:9}" + "".join(f"{x:9.2f}" for x in v) + f"{sum(v):9.2f}")
        v = [sum(med[ph, c] for ph in PHASES) for c in COLS]
        print(f"{'sum':9}" + "".join(f"{x:9.2f}" for x in v) + f"{sum(v):9.2f}")
        assert abs(sum(v) - med["total"]) < 0.05 * med["total"], "time unaccounted for"


if __name__ == "__main__":
    if sys.argv[1:2] == ["cell"]:
        print(cell(int(sys.argv[2])))
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
