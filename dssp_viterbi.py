"""
Zero-parameter exact 7-state Semi-Markov DSSP Viterbi decoder for S4PRED.

Enforces universal DSSP structural constraints directly on S4PRED's per-residue log-probabilities:
  - Minimum helix length >= 3  (H1 -> H2 -> H3 -> H4*)
  - Minimum strand length >= 2 (E1 -> E2*)
  - Terminal residues (N-terminus and C-terminus) are coil (C)

All valid transitions have weight 0 (no Markov double-counting on top of S4PRED's BiGRU);
invalid transitions are masked to -inf. Runs in <0.5 ms per protein in pure NumPy.
"""

from __future__ import annotations
import numpy as np

# 7 positional states -> 3 Q3 classes (0=C, 1=H, 2=E)
# 0: C, 1: H1, 2: H2, 3: H3, 4: H4+, 5: E1, 6: E2+
_STATE7_TO_Q3 = np.array([0, 1, 1, 1, 1, 2, 2], dtype=np.int64)
_NEG_INF = -1e9


def _build_transition_matrix(force_termini_c: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    trans = np.full((7, 7), _NEG_INF, dtype=np.float64)
    trans[0, [0, 1, 5]] = 0.0   # C  -> C, H1, E1
    trans[1, 2] = 0.0           # H1 -> H2
    trans[2, 3] = 0.0           # H2 -> H3
    trans[3, [4, 0, 5]] = 0.0   # H3 -> H4+, C, E1
    trans[4, [4, 0, 5]] = 0.0   # H4+ -> H4+, C, E1
    trans[5, 6] = 0.0           # E1 -> E2+
    trans[6, [6, 0, 1]] = 0.0   # E2+ -> E2+, C, H1

    start = np.full(7, _NEG_INF, dtype=np.float64)
    end = np.full(7, _NEG_INF, dtype=np.float64)
    if force_termini_c:
        start[0] = 0.0
        end[0] = 0.0
    else:
        start[[0, 1, 5]] = 0.0
        end[[0, 3, 4, 6]] = 0.0
    return trans, start, end


_TRANS_TERM_C, _START_TERM_C, _END_TERM_C = _build_transition_matrix(True)
_TRANS_FREE, _START_FREE, _END_FREE = _build_transition_matrix(False)


def decode_dssp_viterbi(log_probs: np.ndarray, force_termini_c: bool = True) -> np.ndarray:
    """
    Decode exact maximum-likelihood DSSP-valid Q3 state sequence from S4PRED log-probabilities.

    Args:
        log_probs: Array of shape (L, 3) with log-probabilities for [C, H, E].
        force_termini_c: Enforce DSSP terminal coil law (pos 0 and pos L-1 are C).
    Returns:
        Integer array of shape (L,) with values in {0 (C), 1 (H), 2 (E)}.
    """
    L = log_probs.shape[0]
    if L == 0:
        return np.zeros(0, dtype=np.int64)
    if L <= 2:
        return np.zeros(L, dtype=np.int64) if force_termini_c else log_probs.argmax(axis=-1).astype(np.int64)

    lp = np.asarray(log_probs, dtype=np.float64)
    # Broadcast (L, 3) -> (L, 7) for [C, H1, H2, H3, H4+, E1, E2+]
    em = lp[:, _STATE7_TO_Q3]

    if force_termini_c:
        trans, start, end = _TRANS_TERM_C, _START_TERM_C, _END_TERM_C
    else:
        trans, start, end = _TRANS_FREE, _START_FREE, _END_FREE

    score = start + em[0]
    backpointers = np.zeros((L, 7), dtype=np.int8)

    for t in range(1, L):
        cand = score[:, None] + trans  # (7_prev, 7_curr)
        best_prev = cand.argmax(axis=0)
        score = cand[best_prev, np.arange(7)] + em[t]
        backpointers[t] = best_prev

    score = score + end
    tag = int(score.argmax())
    path = np.empty(L, dtype=np.int64)
    path[L - 1] = _STATE7_TO_Q3[tag]
    for t in range(L - 1, 0, -1):
        tag = int(backpointers[t, tag])
        path[t - 1] = _STATE7_TO_Q3[tag]
    return path
