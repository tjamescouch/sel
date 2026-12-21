"""What one training step of the stories transformer costs in sel, and in the
same model written by hand in JAX (hand_jax.py). This is the benchmark's
"heavy work" figure: both sides compile to JAX, so the ratio is what sel's
abstraction costs once start-up is paid.

    python examples/files/stories/step_time.py      # about 8 minutes; writes ../benchmark/step.json

Each of the four cells runs in a fresh process. sel: one discarded 50-step
run, then the difference between a 250-step and a 50-step run, twice, the
faster kept; that is everything a step costs inside Program.run, drawing the
batch included. Hand-written: 100 steps after a warm-up, twice, the faster kept.
"""
import json
import os
import pathlib
import subprocess
import sys
import time

here = pathlib.Path(__file__).resolve().parent


def sel_cell():
    sys.path.insert(0, str(here))
    import run
    import sel
    d = run.setup()
    p = sel.Program((here / "stories.sel").read_text(),
                    data=dict(Str=d["tr"], Xte=d["Xte"], Yte=d["Yte"], V=len(d["vocab"])))

    def t(n):
        t0 = time.perf_counter()
        p.run("fit", via=f"adam(0.001, {n}) batch 64 measure 64")
        return time.perf_counter() - t0
    t(50)
    print(sel.__file__, file=sys.stderr)
    print(min((t(250) - t(50)) / 200 for _ in range(2)) * 1e3)


def fresh(args, f32):
    # this checkout's sel, whatever is installed: a relative PYTHONPATH would not survive cwd
    src = str(here.parent.parent.parent / "src")
    env = dict(os.environ, SEL_F32="1" if f32 else "0",
               PYTHONPATH=os.pathsep.join([src, os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, *args], capture_output=True, text=True, env=env, cwd=here)
    if r.returncode:
        raise SystemExit(r.stderr[-2000:])
    return r.stdout.strip().splitlines()


def main():
    out = {}
    for prec in ("float64", "float32"):
        f32 = prec == "float32"
        sel_ms = float(fresh([__file__, "cell"], f32)[-1])
        hand = fresh([str(here / "hand_jax.py"), "f32" if f32 else "f64"], f32)
        hand_ms = min(float(line.split()[1]) for line in hand if line.endswith("ms/step"))
        out[prec] = {"sel_ms": round(sel_ms, 1), "hand_ms": round(hand_ms, 1)}
        print(prec, out[prec], flush=True)
    sys.path.insert(0, str(here.parent / "benchmark"))
    import hardware
    out["hardware"] = hardware.describe()
    out["date"] = time.strftime("%Y-%m-%d")
    (here.parent / "benchmark" / "step.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    sel_cell() if sys.argv[1:] == ["cell"] else main()
