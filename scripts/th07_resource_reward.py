"""Apply discounted TH07 pickup progress shaping to verified native decision states."""

import numpy as np

from scripts.th07_native_duration import shape_progress


def shape_stage1_resources(base, discounts, *, points, next_extend, power, terminated):
    """Use original Stage 1 counter reads at every decision boundary.

    The account keeps the sparse Stage 2/life goal. On a true objective
    terminal or Game Over, the item potential is zero. A playable cutoff
    keeps its observed item value so the caller can shift the bootstrap.
    """
    values, rates = np.asarray(base, dtype=np.float64), np.asarray(discounts, dtype=np.float64)
    point, threshold, strength = (np.asarray(state) for state in (points, next_extend, power))
    if values.ndim != 1 or not isinstance(terminated, (bool, np.bool_)):
        raise ValueError("Expected a reward vector and an explicit original endpoint state")
    count = len(values) + 1
    if any(state.shape != (count,) or state.dtype.kind not in "iu" for state in (point, threshold, strength)):
        raise ValueError("Each resource state must be a verified integer at one original boundary")
    if (np.any(point < 0) or np.any(point[1:] < point[:-1]) or np.any(threshold < 1)
            or np.any(threshold[1:] < threshold[:-1]) or np.any((strength < 0) | (strength > 128))):
        raise ValueError("Original counters left the verified Stage 1 range")
    potential = .25 * np.minimum(point / threshold, 1.) + .15 * (strength / 128)
    if terminated:
        potential[-1] = 0.
    shaped = shape_progress(values, potential, rates)
    return shaped, float(potential[-1])
