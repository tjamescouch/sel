"""The last check before a solution is certified: look for a lower point.
It lives in the prelude, so that a compiled program makes the same check."""
from .._prelude import (DENSE_MAX, DROP_REL, MAX_AXES, RADII, RANDOM_DIRECTIONS, ROUNDING,  # noqa: F401
                        _lower_point_large, lower_point)
