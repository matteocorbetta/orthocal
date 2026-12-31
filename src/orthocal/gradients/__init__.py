"""What we do with df/dt before it reaches the bias GP. Knows no BO package."""

from orthocal.gradients.curves import CurveGradient
from orthocal.gradients.directions import Directions, FaintDirections

__all__ = ["CurveGradient", "Directions", "FaintDirections"]
