"""What the benchmark ran on, so a reader can tell a language from a machine.

SEL runs on whatever JAX was installed for: the CPU, or a GPU when jax[cuda]
is present. Most references are numpy or scipy, which only use the CPU. When
JAX is on a GPU, a time for SEL against a time for numpy compares two
processors, not two ways of writing the same mathematics, and the report says
so on every such row.
"""
import os
import platform
import subprocess


def _cpu() -> str:
    try:
        if platform.system() == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True).stdout.strip()
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _blas() -> str:
    import numpy as np
    try:
        cfg = np.show_config(mode="dicts")
        b = cfg["Build Dependencies"]["blas"]
        return f"{b.get('name', '?')} {b.get('version', '')}".strip()
    except Exception:
        return "unknown"


def describe() -> dict:
    import jax
    import numpy as np
    import scipy
    devs = jax.devices()
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu": _cpu(),
        "cores": os.cpu_count(),
        "python": platform.python_version(),
        "jax": jax.__version__,
        "jax_backend": jax.default_backend(),
        "jax_devices": sorted({f"{d.platform}:{getattr(d, 'device_kind', d.platform)}" for d in devs}),
        "x64": bool(jax.config.jax_enable_x64),
        "numpy": np.__version__,
        "blas": _blas(),
        "scipy": scipy.__version__,
        "threads": {k: os.environ[k] for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                 "MKL_NUM_THREADS", "XLA_FLAGS") if k in os.environ},
    }


def on_accelerator(hw: dict) -> bool:
    return hw["jax_backend"] != "cpu"


def caveat(hw: dict, reference_uses: str) -> str:
    """The note a row carries when its two sides did not run on the same kind
    of processor. `reference_uses` is "cpu" for numpy/scipy, "jax" for a
    reference written in JAX (which runs where SEL does)."""
    if on_accelerator(hw) and reference_uses == "cpu":
        kind = ", ".join(d for d in hw["jax_devices"] if not d.startswith("cpu"))
        return f"SEL on {kind}, the reference on the CPU: a hardware difference, not a language one"
    return ""
