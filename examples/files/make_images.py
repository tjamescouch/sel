"""Regenerate every example's picture.

Runs each example's run.py with this interpreter and checks that its image
(<example>/<example>.png) exists and was rewritten. Exits non-zero if any
run fails or leaves its image missing.

    python examples/files/make_images.py              # all of them, ~9 minutes
    python examples/files/make_images.py trefoil zoo  # just some
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent          # examples/files
ROOT = HERE                           # the example dirs live here too
EXAMPLES = ["hello", "transformer", "bilevel", "grpo", "soapfilm", "heavyfilm", "arbitrage", "pendulum",
            "zoo", "stokes", "trefoil", "optimizers", "schrodinger", "orbitals",
            "transport", "turing", "swarm", "geodesic", "maxwell", "frontier", "curves", "wiener", "denoise", "vortex", "merton", "blowup", "nls3d", "ct", "modern",
            "bec", "choreo", "codec", "schwarz", "dualcontour", "kan", "diffusion", "bell", "overdrive", "schmitt", "nosecone", "pll",
            "wells", "ring", "chirp", "raytrace", "teapot", "nurbs", "magnet", "thinfilm", "solitons", "reforming", "flow", "convection"]
# examples/files/stories is left out on purpose: its run.py trains for about a
# quarter-hour (python examples/files/stories/run.py regenerates stories.png)

picked = [a for a in sys.argv[1:] if a in EXAMPLES] or EXAMPLES
unknown = [a for a in sys.argv[1:] if a not in EXAMPLES]
if unknown:
    raise SystemExit(f"unknown example(s) {unknown}; choose from {EXAMPLES}")

failures = []
for name in picked:
    img = ROOT / name / f"{name}.png"
    before = img.stat().st_mtime if img.exists() else None
    t = time.time()
    r = subprocess.run([sys.executable, str(ROOT / name / "run.py")],
                       capture_output=True, text=True)
    wrote = img.exists() and (before is None or img.stat().st_mtime > before)
    ok = r.returncode == 0 and wrote
    print(f"{name:<12} {'ok' if ok else 'FAILED':<7} {time.time() - t:6.1f} s   "
          + (str(img.relative_to(ROOT)) if wrote else "no image"))
    if not ok:
        failures.append(name)
        tail = (r.stdout + r.stderr).strip().splitlines()[-6:]
        for line in tail:
            print(f"    | {line}")

if failures:
    raise SystemExit(f"\n{len(failures)} example(s) left no image: {', '.join(failures)}")
print(f"\nall {len(picked)} images in place")
