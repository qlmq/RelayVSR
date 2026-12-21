# Added in this fork (2026-12-21). Licensed under the Apache License, Version 2.0,
# like the rest of RelayVSR (see LICENSE).
"""Output size from a height, and which model (2x or 4x) makes it.

Both models have a fixed scale, so for a given output size the input is first
resized to exactly a half (2x model) or a quarter (4x model) of it. The two do
the same work for the same output, so only quality decides between them.
"""

import math
from fractions import Fraction

# Output sizes are multiples of this, so that a half and a quarter are whole.
SIZE_MULTIPLE = 4
# From this enlargement (output height / input height) on, the 4x model. Between 2 and
# 4 the 2x model came out closer to the ground truth (docs/performance.md).
MODEL_4X_FROM = Fraction(4)


def size_for_height(height, input_height, input_width, pixel_aspect=1):
    """(height, width) with the input's display aspect ratio in square pixels,
    the width rounded to a multiple of SIZE_MULTIPLE."""
    width = Fraction(height * input_width, input_height) * Fraction(pixel_aspect)
    units = math.floor(width / SIZE_MULTIPLE + Fraction(1, 2))
    return height, SIZE_MULTIPLE * max(1, units)


def choose_model_scale(height, input_height):
    """2 or 4: the model for an output of this height."""
    return 4 if Fraction(height, input_height) >= MODEL_4X_FROM else 2
