"""The independent side of the comparison: scipy integrates both gate
ODEs to machine accuracy, and the chatter and thresholds are measured
from waveforms, not asserted."""
import numpy as np
from scipy.integrate import solve_ivp


def vin_parts(t):
    ramp = 0.25 + 2.8 * (1.0 - np.sqrt((2.0 * t - 1.0) ** 2 + 0.004))
    noise = (0.14 * np.sin(2.0 * np.pi * 15.0 * t)
             + 0.09 * np.sin(2.0 * np.pi * 23.0 * t + 0.7))
    return ramp + noise, ramp


def integrate(P, beta, ts):
    """The same gate ODE, solved by RK45 at tight tolerance."""
    def f(t, y):
        v = y[0]
        vplus = (1 - beta) * P["Vref"] + beta * v
        vin, _ = vin_parts(t)
        target = P["Vdd"] * 0.5 * (1 + np.tanh(P["G"] * (vplus - vin)))
        return [(target - v) / P["tau"]]

    sol = solve_ivp(f, [0.0, 1.0], [P["Vdd"]], rtol=1e-10, atol=1e-12,
                    dense_output=True, max_step=1e-3)
    return sol.sol(ts)[0]


def excess_travel(ts, v, lo, hi):
    """Total variation minus the net swing over a window: zero for one
    clean monotone transition, volts of extra travel for chatter."""
    m = (ts >= lo) & (ts <= hi)
    return float(np.abs(np.diff(v[m])).sum() - abs(v[m][-1] - v[m][0]))


def switch_times(ts, v, vdd):
    """Mid-rail crossing times: output falling, then rising."""
    mid = vdd / 2
    sign = np.sign(v - mid)
    idx = np.nonzero(np.diff(sign) != 0)[0]
    return ts[idx]
