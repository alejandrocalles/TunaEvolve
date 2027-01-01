"""The objective of the linear codes tasks, shared by their evaluators."""

import math
from typing import Sequence


def minimum_distance(weight_distribution: Sequence[int]) -> int:
    """The smallest nonzero weight with a codeword, or 0 if there is none."""
    return next((weight for weight in range(1, len(weight_distribution)) if weight_distribution[weight] > 0), 0)


def softlex_score(weight_distribution: Sequence[int], distance_cap: int, base: int) -> float:
    """The softlex score of a code, from its weight distribution A_0, ..., A_n:

        -log_base(1 + sum_{w=1}^{distance_cap} A_w * base^(distance_cap - w))

    With `base` larger than the number of codewords (e.g. 2^k), it orders
    codes lexicographically: first by minimum distance d, then by fewer
    codewords of weight d, then of weight d + 1, and so on up to
    `distance_cap`. It equals d - distance_cap - log_base(A_d + A_(d+1)/base + ...),
    is never positive, and is 0 exactly when d > distance_cap.

    The sum is computed with exact integers, which `math.log` accepts at any
    size.
    """
    total = 1 + sum(
        int(weight_distribution[weight]) * base ** (distance_cap - weight)
        for weight in range(1, min(distance_cap, len(weight_distribution) - 1) + 1)
    )
    return -math.log(total, base)
