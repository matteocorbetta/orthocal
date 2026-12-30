# Usage

<!-- Scaffold: the text in italics says what each section will contain. -->

## 1. The two lines

_`OrthogonalBias`, created once, and `OrthogonalObjective`, created after each run of the model. The BoTorch loop around them._

## 2. What you provide

_`x`, `y`, `T` and `curves`: meaning and shape of each. The gradient comes from the emulator, or from your own function._

## 3. Hyperparameters of the bias

_`FittedHyperparameters` (default), `FixedHyperparameters`, `AveragedHyperparameters`: when to use each._

## 4. Reading the results

_`scores` (the objective function J at each run), `directions` (the directions of t along which orthogonality is imposed) and `bias_at(t)` (the corrected prediction at new points)._

## 5. Limits

_What orthocal does not do yet, and when not to trust the uncertainty._
