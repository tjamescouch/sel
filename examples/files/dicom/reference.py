"""Independent checks for the DICOM reconstruction: the same NumPy/SciPy
solvers the ct example is held to, single-sourced from examples/files/ct and
resized to this grid (ct/reference.py keeps the grid in a module global)."""
import importlib.util
import pathlib

_path = pathlib.Path(__file__).parent.parent / "ct" / "reference.py"
_spec = importlib.util.spec_from_file_location("ct_reference", _path)
ct = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ct)


def _sized(f):
    def g(d, *args):
        ct.N = int(d["m"])
        return f(d, *args)
    return g


projector = _sized(ct.projector)
fbp = _sized(ct.fbp)
ridge = _sized(ct.ridge)
tv = _sized(ct.tv)
