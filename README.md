# Where Should a Diffusion Model Spend Four Denoising Steps?

Jason Whitten, CSCI 267, Fall 2026.

This small diffusion experiment holds the trained denoiser and the number of model evaluations fixed. It compares evenly spaced noise angles with angles selected using a Gaussian proxy fitted to the training data. The data consist of an elongated two-dimensional Gaussian and a circular control. All data are simulated. No pretrained weights or external datasets are required.

[Open the executed notebook in Google Colab](https://colab.research.google.com/github/MokshaDev24/csci267-diffusion-schedules/blob/main/Diffusion_Schedules.ipynb)

## Run the experiment

Use Python 3.10 or newer. The primary experiment uses the Python standard library. The independent neural comparison uses PyTorch. Both run on a CPU.

    python3 experiment.py --out results

The command fits ten denoisers and produces 60 comparison rows: two datasets × five seeds × three step budgets × two schedules. It writes the per-run metrics to results/runs.csv and the summary and machine information to results/summary.json. The independent seeds, parameters, splits, and candidate schedules are defined at the top of experiment.py. Runtime depends on the machine. Timing columns will vary on reruns.

Open Diffusion_Schedules.ipynb in Colab or Jupyter and run all cells for a self-contained version. It includes the same fitting, selection, and evaluation code along with saved representative outputs. See design.md for the hypothesis specified before the comparison.

## Nonlinear PyTorch check

Run from the repository root in a Python 3.11 environment. The archived run used PyTorch 2.9.0 on one CPU thread. Google Colab includes PyTorch. For a local environment:

    python3 -m pip install -r requirements.txt
    python3 neural_check.py --out results

This trains a fresh two-hidden-layer network on each of five new seeds and both targets. The hidden layers have 32 SiLU units each. Each network takes 800 Adam updates at learning rate 0.002 and batch size 256. Both four-step schedules share the trained network, starting noise, and held-out target sample. Grid selection uses training variances. The notebook runs this check as well. Results and machine information are in results/neural_runs.csv and results/neural_environment.json. The CSV includes validation velocity MSE at four training updates and separate axis errors.

## Result

At four steps on the ellipse, mean held-out Gaussian Wasserstein-2 distance fell from 1.295 to 0.852 over five seeds. The circular control selected the uniform grid at every budget. On the ellipse, short-axis spread error increased even as total error fell. The follow-up nonlinear network reduced mean four-step W2 from 1.325 to 0.923 on the ellipse and reproduced the circular tie. These tests concern synthetic Gaussian targets. For nonlinear outputs the fitted-Gaussian metric captures means and covariances only.

## Sources and contributions

- [Ho, Jain, and Abbeel (2020), Denoising Diffusion Probabilistic Models](https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html).
- [Benita, Elad, and Keshet (2025), Spectral Analysis of Diffusion Models with Application to Schedule Design](https://proceedings.neurips.cc/paper_files/paper/2025/hash/031bd3fc62939fcb38ed887c6f66d5c7-Abstract-Conference.html).
- [Song, Meng, and Ermon (2021), Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502).

- [Salimans and Ho (2022), Progressive Distillation for Fast Sampling of Diffusion Models](https://arxiv.org/abs/2202.00512), velocity parameterization.
- [PyTorch](https://pytorch.org/), tensors, automatic differentiation, neural-network layers, and Adam in the independent comparison.

The project uses a custom radial-basis velocity denoiser and a restricted one-parameter schedule search. OpenAI Codex assisted with experiment design, implementation, execution, and drafting. No author code, pretrained models, private data, or downloaded datasets were used.
