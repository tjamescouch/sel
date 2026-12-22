#!/usr/bin/env python3
"""Run the adversarial programs: does each still do what its comments say?

    python adversarial/run.py            check adversarial/suite.json still holds
    python adversarial/run.py --write    rewrite it from what sel does now

The cases are in the conformance suite's format (`-- expect ...` comments,
see tools/make_conformance.py) and suite.json is in its format too, so
another implementation can run them the way it runs conformance/suite.json."""
import importlib.util
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "make_conformance", HERE.parent / "tools" / "make_conformance.py")
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)
mc.CASES = HERE / "cases"
mc.SUITE = HERE / "suite.json"

if __name__ == "__main__":
    sys.exit(mc.main())
