# Where Should a Diffusion Model Spend Four Denoising Steps?

Jason Whitten, CSCI 267, Fall 2026.

This small diffusion experiment holds the trained denoiser and the number of model evaluations fixed. It compares evenly spaced noise angles with angles selected using a Gaussian proxy fitted to the training data. The data consist of an elongated two-dimensional Gaussian and a circular control. All data are simulated. No pretrained weights or external datasets are required.

[Open the executed notebook in Google Colab](https://colab.research.google.com/github/MokshaDev24/csci267-diffusion-schedules/blob/main/Diffusion_Schedules.ipynb)

## Run the experiment

Use Python 3.10 or newer. The experiment uses only the Python standard library.

    python3 experiment.py --out results

The command fits ten denoisers and produces 60 comparison rows: two datasets × five seeds × three step budgets × two schedules. It writes the per-run metrics to results/runs.csv and the summary and machine information to results/summary.json. The independent seeds, parameters, splits, and candidate schedules are defined at the top of experiment.py. Runtime depends on the machine. Timing columns will vary on reruns.

Open Diffusion_Schedules.ipynb in Colab or Jupyter and run all cells for a self-contained version. It includes the same fitting, selection, and evaluation code along with saved representative outputs. See design.md for the hypothesis specified before the comparison.

## Result

At four steps on the ellipse, mean held-out Gaussian Wasserstein-2 distance fell from 1.295 to 0.852 over five seeds. The circular control selected the uniform grid at every budget. On the ellipse, short-axis spread error increased even as total error fell. The result concerns synthetic Gaussian data and a compact, axis-separable denoiser.

## Sources and contributions

- [Ho, Jain, and Abbeel (2020), Denoising Diffusion Probabilistic Models](https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html).
- [Benita, Elad, and Keshet (2025), Spectral Analysis of Diffusion Models with Application to Schedule Design](https://proceedings.neurips.cc/paper_files/paper/2025/hash/031bd3fc62939fcb38ed887c6f66d5c7-Abstract-Conference.html).
- [Song, Meng, and Ermon (2021), Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502).

The project uses a custom radial-basis velocity denoiser and a restricted one-parameter schedule search. OpenAI Codex assisted with experiment design, implementation, execution, and drafting. No author code, pretrained models, private data, or downloaded datasets were used.
