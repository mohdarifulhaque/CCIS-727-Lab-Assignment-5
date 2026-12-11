# Lab Assignment 5: Generating Handwritten Digits with a GAN

PyTorch DCGAN-style GAN trained on a seeded 10,000-image subset of the MNIST training set. It runs a 5-epoch baseline and then a controlled comparison where only the discriminator learning rate changes (2e-4 vs 1e-3).

## Contents
| File | Purpose |
|---|---|
| `GAN_MNIST_Lab5.ipynb` | **Executed notebook with outputs.** Covers data prep and config, both networks with layer summaries, the training loop with update checks, loss plots, fixed-noise checkpoint grids, the LR comparison, and diversity diagnostics. |
| `report/Lab5_GAN_Report.pdf` | Written report with figures, tables and the 585-word analysis. |
| `analysis.md` | Analysis text used in the PDF. |
| `build_report.py` | Rebuilds the PDF from `outputs/`. |
| `outputs/figures/*.png` | Labelled figures (REAL vs GENERATED) saved by the notebook. |
| `outputs/results.json`, `outputs/comparison_table.csv` | Per-epoch metrics, runtimes, environment, diversity metrics. |
| `outputs/fixed_noise.pt`, `outputs/subset_indices.npy` | The 16 fixed evaluation noise vectors and the subset indices, saved for reproducibility. |

## Setup and run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace GAN_MNIST_Lab5.ipynb   # or open it and Run All
python build_report.py                                                      # optional: rebuild the PDF
```
- On first run, MNIST (~11 MB) is downloaded into `data/`, which is not submitted. If torchvision's default mirrors are blocked, the notebook falls back to a GitHub mirror of the same files (MD5-verified).
- The notebook uses CUDA, Apple MPS or CPU automatically. The submitted run used **CPU only** (Intel Xeon @ 2.80 GHz, 2 threads). Each training run took about 160 s, and the whole notebook took about 6 min.
- For slow hardware, set `USE_COMPUTE_OPTION = True` in the first code cell. This uses 5,000 images, 3 epochs and checkpoints at 0/1/2/3.
- Seeds are fixed (global 42, fixed noise 1234), so re-running on the same hardware and library versions reproduces the logged losses. Other hardware or versions may differ slightly.

## Sources for adapted code
- TensorFlow DCGAN tutorial: https://www.tensorflow.org/tutorials/generative/dcgan. Changes: ported to PyTorch, smaller generator widths, discriminator outputs logits with `BCEWithLogitsLoss`, Adam beta1 = 0.5, explicit D-freezing during the G step, and update assertions.
- Goodfellow et al. (2014) for the GAN objective; Radford et al. (2016) for DCGAN initialisation.
