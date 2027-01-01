# orthocal documentation

orthocal corrects a model that is not perfect. It adds a bias to the model, and keeps this bias **orthogonal** to the
gradient of the model, so that the parameters of the model stay well determined. It plugs into BoTorch.

| Page | Question it answers |
|---|---|
| [Orthogonality](orthogonality.md) | What is the orthogonality condition, why is it needed, and what does it change? |
| [Usage](usage.md) | How do I use it with my model and BoTorch? |

New here? Run the three examples first: the [quickstart](../examples/quickstart/README.md), then
[unknown_bias](../examples/unknown_bias/README.md), then
[uncertainty_on_params](../examples/uncertainty_on_params/README.md).

Want to see the math at work? [orthogonality_conditioning](../examples/orthogonality_conditioning/README.md) builds the
covariance matrix by hand on 3 measurements, and shows where the orthogonality condition enters.
