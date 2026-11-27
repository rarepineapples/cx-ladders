"""Stim version of the constant-depth CX ladder, checked against the naive ladder.

Same construction as cx_ladder.py (see the docstring there). Qubit layout:
data d_1..d_n are qubits 0..n-1, ancillas a_1..a_K are qubits n..n+K-1.

The classical fix-up uses Stim's measurement-record feedback: ``CX rec[-i] q``
flips q if the i-th most recent measurement was 1. Stim has no XOR expression,
so X^{M_k} with M_k = m_1 + ... + m_k is written as k separate feedback flips
(one per m_j); applying them all gives the same parity.

Run:  python stim_ladder.py
"""

from __future__ import annotations

import numpy as np
import stim


def num_gadgets(n: int) -> int:
    return n // 2


def naive_ladder(n: int) -> stim.Circuit:
    c = stim.Circuit()
    for j in range(n - 1):
        c.append("CX", [j, j + 1])
        c.append("TICK")
    return c


def constant_depth_ladder(n: int) -> stim.Circuit:
    K = num_gadgets(n)
    c = stim.Circuit()
    if K == 0:
        return c
    anc = [n + k for k in range(K)]
    first = [2 * k + 1 for k in range(K)]                          # d_{2k}
    second = [2 * k + 2 if 2 * k + 2 < n else None for k in range(K)]  # d_{2k+1}
    prev = [2 * k for k in range(K)]                               # d_{2k-1}

    c.append("H", anc)                                             # layer 0
    c.append("TICK")
    c.append("CX", [q for k in range(K) for q in (anc[k], first[k])])  # layer 1
    c.append("TICK")
    passes = [q for k in range(K) if second[k] is not None for q in (first[k], second[k])]
    if passes:
        c.append("CX", passes)                                     # layer 2: pass
        c.append("TICK")
    c.append("CX", [q for k in range(K) for q in (prev[k], anc[k])])  # layer 3: inject
    c.append("TICK")
    c.append("M", anc)                                             # m_1..m_K
    c.append("TICK")

    # Fix-up: m_j is rec[-(K - j)] (0-based j). Gadget k gets flipped by m_0..m_k.
    for k in range(K):
        targets = [first[k]] + ([second[k]] if second[k] is not None else [])
        for j in range(k + 1):
            for q in targets:
                c.append("CX", [stim.target_rec(-(K - j)), q])
    return c


def run_on_input(ladder: stim.Circuit, n: int, x: np.ndarray, shots: int, seed: int):
    """Prepare |x> on the data, apply the ladder, measure data.

    Returns (data results, ancilla results), each shape (shots, ...).
    """
    c = stim.Circuit()
    ones = np.flatnonzero(x).tolist()
    if ones:
        c.append("X", ones)
    c += ladder
    c.append("M", range(n))
    samples = c.compile_sampler(seed=seed).sample(shots)
    return samples[:, -n:], samples[:, :-n]


def check(ns=range(1, 41), inputs_per_n=200, shots=64, seed=2026):
    rng = np.random.default_rng(seed)
    total = 0
    for n in ns:
        fast = constant_depth_ladder(n)
        slow = naive_ladder(n)
        anc_seen = set()
        for _ in range(inputs_per_n):
            x = rng.integers(0, 2, size=n, dtype=np.uint8)
            s = int(rng.integers(1 << 31))
            got, m = run_on_input(fast, n, x, shots, s)
            want, _ = run_on_input(slow, n, x, 1, s)
            expected = np.bitwise_xor.accumulate(x).astype(bool)
            assert (want[0] == expected).all(), (n, x)          # naive ladder sanity check
            if not (got == want[0]).all():
                bad = np.flatnonzero((got != want[0]).any(axis=1))[0]
                raise AssertionError(
                    f"mismatch n={n} x={x.tolist()} m={m[bad].astype(int).tolist()}\n"
                    f" constant-depth: {got[bad].astype(int).tolist()}\n"
                    f" naive:          {want[0].astype(int).tolist()}")
            anc_seen.update(map(bytes, np.packbits(m, axis=1)))
            total += shots
        # Make sure the random ancilla outcomes really were exercised.
        K = num_gadgets(n)
        if K:
            assert len(anc_seen) > 1, n
    return total


if __name__ == "__main__":
    print(constant_depth_ladder(7).diagram())
    for n in (4, 7, 8, 40):
        layers = constant_depth_ladder(n).without_noise().num_ticks
        print(f"n = {n}: {layers - 1} quantum layers + measure "
              f"(naive {naive_ladder(n).num_ticks}), {num_gadgets(n)} ancillas")
    shots = check()
    print(f"OK: constant-depth ladder matched the naive ladder on all "
          f"{shots} shots (n = 1..40, 200 random bitstrings each, 64 shots per bitstring)")
