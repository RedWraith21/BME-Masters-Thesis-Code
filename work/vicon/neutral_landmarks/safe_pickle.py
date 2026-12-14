"""Load a pickle while allowing only numpy arrays and plain Python containers."""
import pickle
import sys

ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
           ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
           ("numpy._core.multiarray", "scalar"), ("collections", "OrderedDict")}


class Safe(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def load(path):
    with open(path, "rb") as fh:
        return Safe(fh).load()


if __name__ == "__main__":
    for p in sys.argv[1:]:
        d = load(p)
        print(p.split("Videos/")[-1])
        if isinstance(d, dict):
            for k, v in d.items():
                print("  ", k, getattr(v, "shape", ""), v if getattr(v, "size", 99) <= 12 else "")
        else:
            print("  ", type(d), d)
