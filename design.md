# Experiment specified before the comparison
Question: With four, eight, or sixteen denoiser evaluations, can training-covariance-based selection of a time grid reduce held-out distribution error compared with uniform angular spacing?
Prediction: On an elongated Gaussian, spectral selection will reduce Gaussian Wasserstein-2 error, with the largest absolute gain at four steps. On a unit circle-shaped Gaussian the uniform grid should remain competitive.
Primary endpoint: mean held-out Gaussian W2 over seeds 11, 23, 37, 53 and 71. Report between-seed sample standard deviation. Inspect per-axis spread errors as a diagnostic. The same trained denoiser and initial noise samples are paired across schedules. The independent test sample is excluded from grid selection. No external data or pretrained weights.

## Follow-up specified after the original comparison, before the new runs
Check the four-step result using a separately trained nonlinear PyTorch network and five new random seeds (101, 113, 127, 139, 151). Hold architecture, training budget (800 Adam updates), and starting noise fixed across schedules. Reapply the same training-only grid selection procedure without tuning on these runs. Look for lower mean fitted-Gaussian W2 on the ellipse and a tie on the circular control. Report relative axis errors as diagnostics even if the aggregate result improves.
