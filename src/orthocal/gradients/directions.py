"""
Which directions of t move the outputs?
=======================================

Some mixes of parameters may do nothing: if only t1 + t2 matters, moving t1 up and t2 down leaves
every output where it is. The condition along such a direction says nothing if the gradient is
exact. With an estimated gradient it is pure error, and it makes us far too sure of t. So we find
these directions and do not impose the condition along them.

The effect of a direction v is the mean square of the change G v, over all the outputs, the
operating points and a few values of t. Each parameter is first rescaled so that its own effect
is 1. The eigenvectors of the matrix of effects are then the directions to look at, and the
eigenvalues their effects: 0 does nothing, 1 is as strong as a typical parameter.

Studied in examples/studies/gradient_study (steps 6 and 7) and multioutput_objective (step 4).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Directions:
    """Directions of t, from the weakest to the strongest."""

    moves: Tensor           # (p, p): column k says how much each parameter moves, in units of t
    effects: Tensor         # (p,)
    imposed: Tensor         # (p,), True or False

    @property
    def kept(self) -> Tensor:
        """The directions along which the condition is imposed, (p, number of directions)."""
        return self.moves[:, self.imposed]

    @property
    def dropped(self) -> Tensor:
        return self.moves[:, ~self.imposed]

    def __str__(self) -> str:
        lines = []
        for move, effect, imposed in zip(self.moves.T, self.effects, self.imposed):
            move = move / move[move.abs().argmax()]
            mix = "  ".join(f"{v:+.2f} t{k + 1}" for k, v in enumerate(move) if abs(v) >= 0.005)
            lines.append(f"{'imposed' if imposed else 'dropped'}  effect {effect:8.2g}   {mix}")
        return "\n".join(lines)


class FaintDirections:
    """Finds the directions of t that hardly move any output.

    tolerance   effect below which a direction is dropped. 0.01: it moves the outputs 10 times
                less than a typical parameter (the effect is a square). 0 drops nothing;
                infinity drops everything, which is Kennedy & O'Hagan.
    """

    #: A parameter weaker than this fraction of the strongest is not scaled all the way up to 1.
    #: For one that does nothing, that would only magnify the error of its gradient.
    SMALLEST_SIZE = 0.1

    def __init__(self, tolerance: float = 0.01):
        self.tolerance = tolerance

    def examine(self, gradients: Tensor, width: Tensor) -> Directions:
        """gradients   scaled df/dt at a few t, (number of t, n, q, p)
        width       typical range of each parameter, (p,): it makes them comparable"""
        G = (gradients * width).flatten(0, -2)
        M = G.mT @ G / len(G)
        size = M.diagonal().sqrt()
        if not size.max() > 0:
            raise ValueError("no parameter moves any output: check the runs and the gradient")
        size = size.clamp_min(self.SMALLEST_SIZE * float(size.max()))
        effects, v = torch.linalg.eigh(M / size / size[:, None])
        effects = effects.clamp_min(0)
        return Directions((width / size)[:, None] * v, effects, effects >= self.tolerance)
