"""SEL against each example's own reference solver: same problem, same machine.

    python examples/files/benchmark/bench.py              # every case, writes results.json
    python examples/files/benchmark/bench.py ring chirp   # some cases
    python examples/files/benchmark/bench.py --list       # what can be compared, and what cannot
    python examples/files/benchmark/bench.py --headline   # the cost of the abstraction in three numbers

How it is fair, and where it is not, is in README.md. In short:

  - each side runs in a fresh process, so neither inherits the other's
    imports, jit caches or warmed memory;
  - COLD is the time from that process's first import to the first answer,
    which is what a user waits for; WARM is the best of a few more solves of
    the same problem in the same process, the steady state once tracing and
    compiling are paid. COLD - WARM is the one-time cost;
  - both answers are reported and compared, so a fast wrong answer shows;
  - the hardware header says where each side ran. SEL runs on JAX's device
    (a GPU when jax[cuda] is installed); numpy and scipy run on the CPU. A row
    whose sides ran on different processors says so.
"""
import json
import pathlib
import subprocess
import sys
import time

here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here))


STACK = {"sel": "import sel",
         "ref": "import numpy, scipy.optimize, scipy.integrate, scipy.linalg, scipy.sparse"}


def cell(name: str, side: str) -> dict:
    """One side of one case, in this fresh process: import that side's stack
    (timed), prepare the shared inputs (not timed), solve once (timed: with
    the import, this is COLD), then solve again a few times (WARM)."""
    t0 = time.perf_counter()
    exec(STACK[side], {})
    t_import = time.perf_counter() - t0
    import cases
    case = cases.CASES[name]
    ctx = case.prepare()
    run = case.sel if side == "sel" else case.ref
    t1 = time.perf_counter()
    answer = run(ctx)
    first = time.perf_counter() - t1
    warm = []
    for _ in range(3 if first < 10 else 1):
        t = time.perf_counter()
        run(ctx)
        warm.append(time.perf_counter() - t)
    out = {"import": t_import, "first": first, "cold": t_import + first, "warm": min(warm),
           "answer": cases.summary(answer)}
    if side == "sel":
        import hardware
        out["hardware"] = hardware.describe()
    return out


def fresh(name: str, side: str, timeout: int) -> dict:
    r = subprocess.run([sys.executable, __file__, "cell", name, side],
                       capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        return {"error": (r.stderr.strip().splitlines() or ["?"])[-1][:300]}
    return json.loads(r.stdout.strip().splitlines()[-1])


def measure(name: str, timeout: int = 1800) -> dict:
    import cases
    case = cases.CASES[name]
    row = {"name": name, "kind": case.kind, "what": case.what, "fair": case.fair}
    runs = [fresh(name, "sel", timeout)]
    if "error" not in runs[0] and runs[0]["cold"] < 20:
        runs.append(fresh(name, "sel", timeout))          # cold: the faster of two
    row["sel"] = min((r for r in runs if "error" not in r), key=lambda r: r["cold"], default=runs[0])
    if case.ref is not None:
        runs = [fresh(name, "ref", timeout)]
        if "error" not in runs[0] and runs[0]["cold"] < 20:
            runs.append(fresh(name, "ref", timeout))
        row["ref"] = min((r for r in runs if "error" not in r), key=lambda r: r["cold"], default=runs[0])
        if "error" not in row["sel"] and "error" not in row["ref"]:
            row["agree"] = case.agree(row["sel"]["answer"], row["ref"]["answer"])
    hw = row["sel"].get("hardware")
    if hw:
        import hardware
        row["hardware_note"] = hardware.caveat(hw, case.ref_on) if case.ref is not None else ""
    return row


def _t(x):
    return "—" if x is None else (f"{x * 1e3:.2g} ms" if x < 0.1 else f"{x:.2f} s" if x < 10 else f"{x:.0f} s")


def _ratio(a, b):
    if not a or not b:
        return "—"
    r = a / b
    return f"{r:.0f}x" if r >= 10 else f"{r:.1f}x" if r >= 1 else f"{r:.2f}x (SEL {1 / r:.{0 if 1 / r >= 2 else 1}f}x faster)"


def table(done: dict) -> str:
    """results.json as the README's markdown: the machine, then one row a case."""
    import cases
    hw = next(r["sel"]["hardware"] for r in done.values() if "hardware" in r.get("sel", {}))
    lines = [f"Measured on {hw['cpu']} ({hw['cores']} cores), {hw['os']}; Python {hw['python']}, "
             f"JAX {hw['jax']} on **{hw['jax_backend']}** ({', '.join(hw['jax_devices'])}), "
             f"numpy {hw['numpy']} ({hw['blas']}), scipy {hw['scipy']}.", ""]
    if any(r.get("hardware_note") for r in done.values()):
        lines += ["**Rows marked † ran SEL on an accelerator and the reference on the CPU: "
                  "they compare processors as much as languages.**", ""]
    lines += ["| case | problem | SEL cold | SEL warm | reference cold | reference warm | warm ratio | answers |",
              "|---|---|---|---|---|---|---|---|"]
    for name in cases.CASES:
        r = done.get(name)
        if r is None:
            continue
        s, f = r.get("sel", {}), r.get("ref", {})
        ratio = _ratio(s.get("warm"), f.get("warm"))
        mark = " †" if r.get("hardware_note") else ""
        star = "" if r["kind"] == "fair" else " *"
        lines.append(f"| {name}{star}{mark} | {r['what']} | {_t(s.get('cold'))} | {_t(s.get('warm'))} | "
                     f"{_t(f.get('cold'))} | {_t(f.get('warm'))} | {ratio} | "
                     f"{r.get('agree', s.get('error', '') or f.get('error', ''))} |")
    return "\n".join(lines)


def cost(done: dict, step: dict) -> dict:
    """The three numbers the page leads with, from results.json and step.json."""
    import statistics
    ok = [r for r in done.values() if "error" not in r.get("sel", {"error": 1})]
    both = [r for r in ok if "ref" in r and "error" not in r["ref"]]
    return {"cases": len(both),
            "startup": statistics.median(r["sel"]["cold"] - r["sel"]["warm"] for r in ok),
            "small": statistics.median(r["sel"]["warm"] / r["ref"]["warm"] for r in both),
            "heavy": {p: step[p]["sel_ms"] / step[p]["hand_ms"] for p in ("float64", "float32")}}


def sentence(done: dict, step: dict) -> str:
    """The cost of the abstraction in one sentence: the top-level README carries it."""
    c = cost(done, step)
    return (f"**SEL costs about {c['startup']:.1f} s to start a program, then {c['heavy']['float64']:.1f}x "
            f"hand-written JAX on heavy work; on small problems a purpose-built solver is a median "
            f"{c['small']:.0f}x faster.**")


def headline(done: dict, step: dict) -> str:
    """The cost of the abstraction as three numbers: the benchmark page opens with this."""
    c, f64, f32 = cost(done, step), step["float64"], step["float32"]
    return "\n".join([
        "| what SEL costs | | how it is measured |",
        "|---|---|---|",
        f"| **To start a program** | **{c['startup']:.1f} s, once** | median over the {len(done)} cases of cold "
        "minus warm: parsing, tracing and compiling |",
        f"| **On heavy work** | **{c['heavy']['float64']:.1f}x hand-written JAX** | one training step of the "
        f"stories transformer: {f64['sel_ms']:.0f} ms against {f64['hand_ms']:.0f} ms in float64, and "
        f"{f32['sel_ms']:.0f} against {f32['hand_ms']:.0f} ({c['heavy']['float32']:.1f}x) in float32 |",
        f"| **On small problems** | **{c['small']:.0f}x a purpose-built solver** | median warm ratio over the "
        f"{c['cases']} cases; most take the reference milliseconds, and there SEL's fixed work per solve "
        "(a general method, then its checks) is nearly all of its time |"])


def main(argv):
    import cases
    if argv[:1] in (["--headline"], ["--sentence"]):
        done = json.loads((here / "results.json").read_text())
        step = json.loads((here / "step.json").read_text())
        print(headline(done, step) if argv[0] == "--headline" else sentence(done, step))
        return
    if argv[:1] == ["cell"]:
        print(json.dumps(cell(argv[1], argv[2])))
        return
    if argv[:1] == ["--table"]:
        print(table(json.loads((here / "results.json").read_text())))
        return
    if argv[:1] == ["--list"]:
        for n, c in cases.CASES.items():
            print(f"{c.kind:4} {n:14} {c.what}")
        for n, why in cases.NOT_COMPARED.items():
            print(f"{'-':4} {n:14} {why}")
        return
    names = argv or list(cases.CASES)
    out = here / "results.json"
    done = json.loads(out.read_text()) if out.exists() else {}
    for n in names:
        t = time.time()
        row = measure(n)
        done[n] = row
        s, r = row["sel"], row.get("ref", {})
        print(f"{n:14} SEL cold {s.get('cold', float('nan')):7.2f} warm {s.get('warm', float('nan')):7.3f}  "
              f"ref cold {r.get('cold', float('nan')):7.2f} warm {r.get('warm', float('nan')):7.3f}  "
              f"{row.get('agree', '')}  {s.get('error', '')}{r.get('error', '')}  ({time.time() - t:.0f} s)",
              flush=True)
        out.write_text(json.dumps(done, indent=1, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1:])
