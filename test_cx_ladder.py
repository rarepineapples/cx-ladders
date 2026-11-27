"""Checks the constant-depth ladder against the naive ladder on Aer.

Run with:  python test_cx_ladder.py   (or pytest)
"""

import itertools

import numpy as np
from qiskit import ClassicalRegister, transpile
from qiskit.quantum_info import Statevector, partial_trace, random_statevector, state_fidelity
from qiskit_aer import AerSimulator

from cx_ladder import (
    constant_depth_cx_ladder,
    fixup_bitstring,
    naive_cx_ladder,
    num_gadgets,
    quantum_depth,
)

SIM = AerSimulator()
NS = range(1, 10)


def prefix_parity(bits):
    return list(itertools.accumulate(bits, lambda p, b: p ^ b))


def test_depth():
    for n in NS:
        depth = quantum_depth(constant_depth_cx_ladder(n))
        assert depth == 4 if n >= 4 else depth <= 4, (n, depth)


def _run_basis(n, x, apply_fixup):
    qc = constant_depth_cx_ladder(n, apply_fixup=apply_fixup)
    prep = qc.copy_empty_like()
    for j, b in enumerate(x):
        if b:
            prep.x(j)
    out = ClassicalRegister(n, "out")
    full = prep.compose(qc)
    full.add_register(out)
    full.measure(range(n), out)
    counts = SIM.run(transpile(full, SIM), shots=32).result().get_counts()
    results = set()
    for key in counts:
        # Qiskit prints registers right-to-left, last-added first: "out m".
        parts = key.split()
        out_bits = [int(c) for c in reversed(parts[0])]
        m_bits = [int(c) for c in reversed(parts[1])] if len(parts) > 1 else []
        if not apply_fixup:
            out_bits = fixup_bitstring(n, out_bits, m_bits)
        results.add(tuple(out_bits))
    return results


def test_basis_states():
    for n in NS:
        for x in itertools.product([0, 1], repeat=n):
            want = {tuple(prefix_parity(x))}
            assert _run_basis(n, x, True) == want, (n, x)
            assert _run_basis(n, x, False) == want, (n, x)


def test_superposition_inputs():
    """Fix-up circuit must act as the ladder unitary on arbitrary input states."""
    rng = np.random.default_rng(1234)
    for n in NS:
        K = num_gadgets(n)
        for _ in range(5):
            psi = random_statevector(2 ** n, seed=int(rng.integers(1 << 31)))
            ideal = psi.evolve(naive_cx_ladder(n))

            qc = constant_depth_cx_ladder(n)
            full = qc.copy_empty_like()
            full.initialize(psi.data, range(n))
            full.compose(qc, inplace=True)
            full.save_statevector()
            sv = Statevector(
                SIM.run(transpile(full, SIM), shots=1).result().get_statevector()
            )
            rho = partial_trace(sv, list(range(n, n + K))) if K else sv
            f = state_fidelity(rho, ideal)
            assert f > 1 - 1e-9, (n, f)


if __name__ == "__main__":
    test_depth()
    print("depth ok")
    test_basis_states()
    print("basis states ok (n = 1..9, all inputs, on-circuit and post-processed fix-up)")
    test_superposition_inputs()
    print("superposition inputs ok (fidelity 1 vs naive ladder)")
