"""Score of a LiDAR object: how likely it is a CAuDri obstacle (0..1).

The camera publishes a score per object (confidence of the network), the LiDAR
objects get a score from their geometry, so the fusion can treat both alike:

    score = w_box * is_box + w_size * size + w_lane * lane

- is_box: the contour is a straight side or a right-angled corner of a box
  (box_classification.is_box), the strongest single feature
- size: 1 for a visible width in [size_min, size_max] (CAuDri boxes are 0.1 to
  0.4 m wide), falling linearly to 0 at size_zero_low and size_zero_high (a box
  seen over its corner can look wider)
- lane: 1 for a lateral distance |y| up to lane_half_width in the vehicle frame
  (on the track ahead), falling linearly to 0 at lane_max (next to the track)

The weights should sum to 1, so the score stays in [0, 1].
"""

import numpy as np


def ramp(value: np.ndarray, zero: float, one: float) -> np.ndarray:
    """Linear ramp from 0 at zero to 1 at one, clipped to [0, 1]."""
    return np.clip(
        (np.asarray(value, dtype=np.float64) - zero) / (one - zero), 0.0, 1.0
    )


def size_score(
    width: np.ndarray,
    *,
    size_min: float,
    size_max: float,
    size_zero_low: float,
    size_zero_high: float,
) -> np.ndarray:
    """1 inside [size_min, size_max], linear to 0 at size_zero_low/high."""
    width = np.asarray(width, dtype=np.float64)
    return np.minimum(
        ramp(width, size_zero_low, size_min),
        1.0 - ramp(width, size_max, size_zero_high),
    )


def lane_score(
    lateral: np.ndarray, *, lane_half_width: float, lane_max: float
) -> np.ndarray:
    """1 up to |lateral| = lane_half_width, linear to 0 at lane_max."""
    return 1.0 - ramp(
        np.abs(np.asarray(lateral, dtype=np.float64)), lane_half_width, lane_max
    )


def object_scores(
    width: np.ndarray,
    lateral: np.ndarray,
    boxes: np.ndarray,
    *,
    weight_box: float,
    weight_size: float,
    weight_lane: float,
    size_min: float,
    size_max: float,
    size_zero_low: float,
    size_zero_high: float,
    lane_half_width: float,
    lane_max: float,
) -> np.ndarray:
    """Return the score of each object (see module docstring).

    Args:
        width: Visible width of the objects in m (distance of the endpoints)
        lateral: Lateral position y of the objects in m in the vehicle frame
        boxes: Whether the object is a box (is_box)
        weight_box: Weight of is_box
        weight_size: Weight of the size score
        weight_lane: Weight of the lane score
        size_min: Smallest width with size score 1 in m
        size_max: Largest width with size score 1 in m
        size_zero_low: Width with size score 0 below size_min in m
        size_zero_high: Width with size score 0 above size_max in m
        lane_half_width: Largest |y| with lane score 1 in m
        lane_max: |y| with lane score 0 in m

    Returns:
        Array of shape (M,) with the scores in [0, 1].
    """
    size = size_score(
        width,
        size_min=size_min,
        size_max=size_max,
        size_zero_low=size_zero_low,
        size_zero_high=size_zero_high,
    )
    lane = lane_score(lateral, lane_half_width=lane_half_width, lane_max=lane_max)
    box = np.asarray(boxes, dtype=np.float64)
    return weight_box * box + weight_size * size + weight_lane * lane
