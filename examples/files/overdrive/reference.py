"""The independent side of the overdrive: the same KCL as an explicit ODE
in u, integrated by scipy to its periodic steady state, plus the harmonic
measurement and the note synthesis."""
import wave

import numpy as np
from scipy.integrate import solve_ivp


def circuit(P, u, t):
    """Everything the circuit does at state u, time t (vectorised)."""
    vin = P["Vin"] * np.sin(2 * np.pi * t)
    vout = -P["Vrail"] * np.tanh(u / P["Vrail"])
    vm = u / P["A"]
    vd = vout - vm
    iD = 2 * P["Is"] * np.sinh(0.95 * np.tanh(vd / 0.95) / P["nVt"])
    return vin, vm, vout, vd, iD


def steady_state(P, ts, cycles=8):
    """Integrate the KCL ODE for `cycles` periods and return u over the
    last one: the periodic steady state the sel constraint selects."""
    def ode(t, y):
        u = y[0]
        vin, vm, vout, vd, iD = circuit(P, u, t)
        num = (vin - vm) / P["Rin"] + (vout - vm) / P["Rf"] + iD
        dvout_du = -(1 - np.tanh(u / P["Vrail"]) ** 2)
        return [-num / (P["Cf"] * (dvout_du - 1 / P["A"]))]

    sol = solve_ivp(ode, [0, cycles], [0.0], rtol=1e-10, atol=1e-12,
                    dense_output=True, max_step=0.01)
    return sol.sol((cycles - 1) + ts)[0]


def harmonics(sig, n_harm=9):
    fft = np.abs(np.fft.rfft(sig)) * 2.0 / len(sig)
    f1 = fft[1] + 1e-12
    orders = np.arange(1, n_harm + 1)
    mags_db = 20.0 * np.log10(np.maximum(fft[orders] / f1, 1e-5))
    thd = 100.0 * np.sqrt(np.sum(fft[2:n_harm + 1] ** 2)) / f1
    return orders, mags_db, thd


def synth_note(one_cycle, freq=220.0, dur=1.4, sr=44100):
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
    idx = ((t * freq) % 1.0) * len(one_cycle)
    y = np.interp(idx, np.arange(len(one_cycle)), one_cycle,
                  period=len(one_cycle))
    return y * np.minimum(t / 0.015, 1.0) * np.exp(-t * 1.4)


def save_wav(path, signal, sr=44100):
    peak = np.max(np.abs(signal)) + 1e-9
    pcm = np.int16(np.clip(signal / peak * 0.85, -1.0, 1.0) * 32767)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
