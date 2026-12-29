"""orthocal: the GP of a model bias, kept orthogonal to the model's gradient."""

from orthocal.bias import BiasGP, FittedHyperparameters, FixedHyperparameters, OrthogonalBias

__all__ = ["BiasGP", "FittedHyperparameters", "FixedHyperparameters", "OrthogonalBias"]
