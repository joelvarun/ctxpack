"""Position-dependent attention model based on the Lost in the Middle phenomenon.

LLMs attend unevenly across the context window: tokens near the beginning and
end receive disproportionately high attention, while tokens in the middle are
partially neglected. This module models that U-shaped attention curve so that
packing strategies can exploit it.

Reference: Liu et al., "Lost in the Middle: How Language Models Use Long
Contexts," NeurIPS 2023.
"""

import numpy as np


def u_curve_weights(n: int, middle_floor: float = 0.4) -> np.ndarray:
    """Compute U-shaped attention weights for n context positions.

    Returns an array of length n where the first and last positions have
    weight 1.0 and the center position has weight ``middle_floor``.  The
    curve between these anchors is a smooth quadratic.

    Args:
        n: Number of positions in the packed context.
        middle_floor: Minimum attention weight at the midpoint.
            Default 0.4 matches the empirical drop observed by Liu et al.

    Returns:
        1-D numpy array of attention weights in [middle_floor, 1.0].
    """
    if n <= 0:
        return np.array([])
    if n == 1:
        return np.array([1.0])

    x = np.linspace(0.0, 1.0, n)
    # Quadratic satisfying w(0) = 1, w(1) = 1, w(0.5) = middle_floor.
    # Solving: a = 4*(1 - middle_floor), so w(x) = a*x^2 - a*x + 1.
    a = 4.0 * (1.0 - middle_floor)
    weights = a * x ** 2 - a * x + 1.0
    return weights
