"""Constant-depth CX ladder via measurement and classical feed-forward.

A CX ladder on data qubits d_1..d_n applies CX(d_1->d_2), CX(d_2->d_3), ...,
CX(d_{n-1}->d_n) in sequence, mapping |x_1..x_n> -> |P_1..P_n> with
P_j = x_1 + ... + x_j (mod 2). Done naively it has depth n - 1.

The construction here uses ceil((n-1)/2) ancillas a_k, one per "gadget".
Gadget k owns a_k and the data qubits d_{2k} and (if it exists) d_{2k+1}:

    layer 0:  H on a_k
    layer 1:  CX a_k -> d_{2k}             (correlated pair, random bit r_k)
    layer 2:  CX d_{2k} -> d_{2k+1}        ("pass"; skipped if d_{2k+1} absent)
    layer 3:  CX d_{2k-1} -> a_k           ("inject" the previous qubit)
    measure a_k -> m_k
    fix:      X on d_{2k}, d_{2k+1} if M_k = m_1 + ... + m_k (mod 2) is 1

Quantum depth is 4 (plus one measurement layer) for every n >= 4, independent
of n. The output is exact and coherent: it works on superposition inputs, not
just basis states, and the ancillas end up in |m_k> (unentangled with data).

Index convention in code is 0-based: data[0] is d_1, anc[0] is a_1, etc.
"""

from __future__ import annotations

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.classical import expr

def naive_cx_ladder(n: int) -> QuantumCircuit:
    """Reference ladder: CX(d_j -> d_{j+1}) for j = 1..n-1, depth n - 1."""
    qc = QuantumCircuit(QuantumRegister(n, "d"), name="naive_cx_ladder")
    for j in range(n - 1):
        qc.cx(j, j + 1)
    return qc


def constant_depth_cx_ladder(n: int, apply_fixup: bool = True) -> QuantumCircuit:
    """Build the constant-depth CX ladder on n data qubits.

    Registers: ``d`` (n data qubits), ``a`` (n // 2 ancillas, start in |0>),
    ``m`` (n // 2 classical bits holding the ancilla outcomes).

    If ``apply_fixup`` is True, the classical fix-up is done on-circuit with
    dynamic-circuit ``if_test`` blocks. If False, the circuit stops after the
    ancilla measurements and you must apply the fix yourself (for example with
    :func:`fixup_bitstring` when the data is measured right away).
    """
    if n < 1:
        raise ValueError("n must be >= 1")

    K = n // 2
    d = QuantumRegister(n, "d")
    a = QuantumRegister(K, "a")
    m = ClassicalRegister(K, "m")
    qc = QuantumCircuit(d, a, m, name=f"const_depth_cx_ladder_{n}")
    if K == 0:  # n == 1: nothing to do
        return qc

    # Gadget k (0-based) owns a[k], d[2k+1], and d[2k+2] if it exists.
    own_first = [2 * k + 1 for k in range(K)]                       # d_{2k}
    own_second = [2 * k + 2 if 2 * k + 2 < n else None for k in range(K)]  # d_{2k+1}
    prev = [2 * k for k in range(K)]                                # d_{2k-1}

    # Layer 0: H on every ancilla.
    for k in range(K):
        qc.h(a[k])
    # Layer 1: CX a_k -> d_{2k}.
    for k in range(K):
        qc.cx(a[k], d[own_first[k]])
    # Layer 2: pass d_{2k} -> d_{2k+1}. (Skipped for the last gadget when n is even.)
    for k in range(K):
        if own_second[k] is not None:
            qc.cx(d[own_first[k]], d[own_second[k]])
    # Layer 3: inject d_{2k-1} -> a_k.
    for k in range(K):
        qc.cx(d[prev[k]], a[k])
    # Measure all ancillas.
    qc.measure(a, m)

    if apply_fixup:
        # M_k = m_1 xor ... xor m_k, built as a classical expression.
        parity = None
        for k in range(K):
            parity = expr.lift(m[k]) if parity is None else expr.bit_xor(parity, m[k])
            with qc.if_test(parity):
                qc.x(d[own_first[k]])
                if own_second[k] is not None:
                    qc.x(d[own_second[k]])
    return qc


def fixup_bitstring(n: int, data_bits: list[int], m_bits: list[int]) -> list[int]:
    """Classical post-processing alternative to the on-circuit fix-up.

    ``data_bits[j]`` is the measured value of d_{j+1} from a circuit built with
    ``apply_fixup=False``; ``m_bits[k]`` is m_{k+1}. Returns P_1..P_n.
    """
    out = list(data_bits)
    M = 0
    for k in range(num_gadgets(n)):
        M ^= m_bits[k]
        for j in (2 * k + 1, 2 * k + 2):
            if j < n:
                out[j] ^= M
    return out


def quantum_depth(qc: QuantumCircuit) -> int:
    """Depth counting only unitary gates (ignores measure and if_test blocks)."""
    return qc.depth(filter_function=lambda inst: inst.operation.name not in
                    ("measure", "if_else", "barrier"))


if __name__ == "__main__":
    for n in (3, 4, 7, 8):
        qc = constant_depth_cx_ladder(n)
        print(f"n = {n}: quantum depth {quantum_depth(qc)} "
              f"(naive {naive_cx_ladder(n).depth()}), ancillas {num_gadgets(n)}")
    print(constant_depth_cx_ladder(7).draw(fold=-1))
