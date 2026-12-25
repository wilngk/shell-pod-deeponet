# POD-DeepONet surrogate for thin concrete shells

Pollet et al. [1] built a dataset of 20,000 thin concrete shells analysed with finite elements
(FE) and trained neural networks to predict their stresses and buckling factor. This repository
applies a DeepONet with a POD basis (principal component analysis of the stress fields) [3] to
the same data. From the four design parameters of a shell, the model predicts its three
principal stress fields and its buckling factor, more accurately than the paper's best model on
every stress measure, after about eight minutes of training on one GPU.

## Results

Test set: 4,000 shells never used for training or model selection. Lower is better.

| | POD-DeepONet | Pollet et al., best MLP |
|---|---|---|
| Stress MAE (kPa), σ1 / σ2 / σ3 | **1.37 / 1.44 / 2.18** | 1.69 / 1.81 / 2.46 |
| Stress RMSE (kPa), σ1 / σ2 / σ3 | **3.38 / 3.93 / 4.35** | 6.26 / 8.20 / 7.68 |
| Peak-stress MAPE (%), σ1 / σ2 / σ3 | **0.24 / 0.17 / 0.13** | 0.30 / 0.51 / 0.16 |
| Buckling MAPE (%) | **0.187** | 0.269 |
| Buckling MAPE, 5 % lowest factors (%) | **0.337** | 0.609 |
| Buckling RMSE | 0.120 | 0.119 |

The average stress error (MAE) is 11 to 20 % lower than the paper's, the RMSE about half, and
the peak error on σ2 three times lower. The buckling MAPE is 30 % lower, and 45 % lower on the
5 % lowest buckling factors, which matter most for design; the buckling RMSE is about the same.
The stress relative L2 error is 0.197 %; with the exact POD coefficients (the best a 64-mode
basis can do) it would be 0.116 %.

Model: 33.9 M parameters, 200 epochs, 8.1 minutes on a Tesla T4, best validation loss at
epoch 195. The numbers and figures come from the executed notebook
[`notebooks/pod_deeponet_colab.ipynb`](notebooks/pod_deeponet_colab.ipynb); the full report is
[`docs/report.pdf`](docs/report.pdf).

<p align="center"><img src="results/figures/predicted_vs_FE.png" width="100%"></p>

*Predicted vs FE buckling factor and peak stresses |σ1|, |σ2|, |σ3| (kPa), 4,000 test shells.*

<p align="center"><img src="results/figures/sigma3_median_shell.png" width="100%"></p>

*σ3 on the median test shell (ranked by relative L2 error), plan view: FE, prediction and error
(kPa). The error stays within ±70 kPa for stresses reaching -25,000 kPa.*

<p align="center"><img src="results/figures/don_pod64_loss_curves.png" width="48%"></p>

*Training and validation losses stay close throughout training: the model does not overfit.*

## Method

**Data.** Square concrete shells on four corner columns, described by four parameters: span
(2-10 m), height-to-span ratio (1/12-1/8), thickness-to-span ratio (1/150-1/50) and Young's
modulus (27-44 GPa). For each shell, a FE analysis gives the principal stresses σ1 ≥ σ2 ≥ σ3 at
each of the 134,724 nodes of a mesh shared by all shells, and the buckling factor. One shell
holds about 800,000 values, so the preprocessing keeps 8,192 randomly chosen nodes (6 % of the
mesh), the same for every shell, after checking that the coordinates, stresses and parameters
of each row belong to the same shell. The split is the paper's: 12,800 training (64 %), 3,200
validation (16 %) and 4,000 test shells (20 %). Training shells fit the network and the PCA
bases; validation shells pick the best model; test shells are used once, at the end.

**PCA (POD).** Each stress field is a vector of 24,576 values (8,192 nodes x 3 stresses). From
the training shells, PCA computes the mean field and the modes φk, ordered from the most to the
least important, and any field is written as the mean plus the first r modes:

$$\mathbf{s}(\boldsymbol{\mu}) \approx \bar{\mathbf{s}} + \sum_{k=1}^{r} c_k(\boldsymbol{\mu})\,\boldsymbol{\varphi}_k,
\qquad c_k = \boldsymbol{\varphi}_k^{T}(\mathbf{s} - \bar{\mathbf{s}})$$

With r = 64, the network predicts 64 coefficients instead of 24,576 values. Replacing the
DeepONet's learned trunk by these modes gives a POD-DeepONet [3], the same idea the paper uses
with 49 modes. A second PCA, on the node coordinates, gives 8 shape coefficients used as inputs.

**Network and training.** 12 standardised inputs: the 4 parameters and the 8 shape
coefficients. The main network copies the paper's stress network (3 hidden layers of 4,096
neurons) and outputs the 64 PCA coefficients; a small second network (3 layers of 128 neurons)
predicts log(λ / E) rather than the buckling factor λ, because λ is proportional to E and the
logarithm turns errors into relative errors. Training minimises the mean squared error of both
outputs with Adam (learning rate 10⁻³, cosine decay to 10⁻⁵, batches of 128, 200 epochs); the
model with the lowest validation error is kept.

## How to run

Training needs a GPU. The simplest path is to prepare the data once on your computer, then
train or evaluate on [Google Colab](https://colab.research.google.com), which gives a free GPU.
Evaluating the trained model also works on a normal computer, without a GPU.

**1. Get the code and the libraries.** Download the repository (green **Code** button, then
**Download ZIP**, or `git clone`), open a terminal in its folder and run:
```bash
python -m pip install -r requirements.txt
```

**2. Get the data.** Download files 6 to 12 of the ConcreteShellFEA dataset from the
[University of Bath Research Data Archive](https://researchdata.bath.ac.uk/1519/)
([doi:10.15125/BATH-01519](https://doi.org/10.15125/BATH-01519)) and extract them into one
folder. Together they form the `PerfectShell_LinearFEA` folder, which must contain `images/` and
`tabular/`.

**3. Edit and run `main.py`.** Set the settings at its top:

| Setting | Meaning |
|---|---|
| `RAW_DATA` | path of the `PerfectShell_LinearFEA` folder |
| `PREPROCESS` | `True` the first time (builds `cache/`, 4.7 GB), then `False` |
| `TRAIN` | `False`: download the trained model of the reported run; `True`: train it again (GPU) |
| `EVALUATE` | `True`: compute the test errors and the figures |

then run:
```bash
python main.py
```

| Step | Writes | Time |
|---|---|---|
| 1. preprocess | `cache/cache_training.pt`, `cache_validation.pt`, `cache_testing.pt` | the longest step; it prints its progress |
| 2. train | `runs/don_pod64_best.pt`, `don_pod64_history.json`, `don_pod64_loss_curves.png` | about 8 min on a T4 GPU |
| 2. or download | `runs/don_pod64_best.pt` (145 MB) | a few seconds to minutes |
| 3. evaluate | `results/don_pod64_results.json`, `results/figures/` | a few minutes, on a CPU or a GPU |

Step 3 prints the table comparing the model with the paper; it should match the one above. To
evaluate only, the testing split is enough at step 1: `preprocess_cache(RAW_DATA, CACHE,
splits=("testing",))`.

**On Colab.** Upload the `cache/` folder to your Google Drive, open a notebook with a GPU
(**Runtime → Change runtime type → T4 GPU**) and run, cell by cell:
```python
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/<username>/shell-pod-deeponet.git
%cd shell-pod-deeponet
!cp -r /content/drive/MyDrive/<your folder>/cache .
```
```python
from pod_deeponet.train import run_training
from pod_deeponet.evaluate import evaluate
run_training("cache", "runs", "don_pod64")
evaluate("runs/don_pod64_best.pt", "cache", "results")
!cp -r results runs /content/drive/MyDrive/<your folder>/     # Colab erases its disk at the end
```

**The trained model.** `runs/don_pod64_best.pt` is attached to the
[v1.0 release](../../releases/tag/v1.0). `main.py` downloads it when `TRAIN = False`; it can
also be downloaded by hand from the release page (**Assets**, then `don_pod64_best.pt`).

**Choosing the amount of data.** `preprocess_cache(..., limit=n)` keeps the first n shells of
each split, and `run_training(..., n_train=n)` trains on the first n training shells of the
full caches, which avoids reading the raw files again.

## Repository layout

| File | Content | Step |
|---|---|---|
| `main.py` | settings and the three steps; the only file to run | all |
| `pod_deeponet/preprocess.py` | `preprocess_cache`: raw files → caches, with the order check | 1 |
| `pod_deeponet/data.py` | `load_split`, `node_coords` | 2, 3 |
| `pod_deeponet/pod.py` | `fit_pca`, `project`, `fit_basis`, `encode`, `reconstruct`, `decode_buckling` | 2, 3 |
| `pod_deeponet/model.py` | `build_mlp`, `ShellPODDeepONet` | 2, 3 |
| `pod_deeponet/train.py` | `train_model`, `run_training`, `save_model`, `load_model`, `download_checkpoint` | 2 |
| `pod_deeponet/metrics.py` | MAE, RMSE, peak MAPE, buckling MAPE; the paper's values | 3 |
| `pod_deeponet/plotting.py` | the figures | 2, 3 |
| `pod_deeponet/evaluate.py` | `evaluate`: test errors vs the paper, figures | 3 |
| `notebooks/pod_deeponet_colab.ipynb` | the executed notebook of the reported run | record |
| `results/` | test errors and figures of the reported run | record |
| `docs/report.pdf` | project report | |

Every file starts with a short comment on what it contains. All output files are named after
the run, `don_pod64` (DeepONet with a 64-mode POD basis).

## Limitations

- **Nodes.** Errors are measured on 8,192 of the 134,724 nodes, and a peak stress here is the
  maximum over these nodes. The paper's measures may use another set of nodes, so the
  comparison is close but not exactly like for like.
- **One run.** The results come from a single training run. An earlier run, with a previous
  version of the notebook, reached 0.17 % relative L2 instead of 0.197 %, so differences of this
  size between runs are expected, and small gaps such as the buckling RMSE are not meaningful.
- **Scope.** Linear FE analyses only, and the test shells come from the same parameter ranges
  as the training shells: extrapolation outside these ranges has not been tested.

## References

1. Pollet M., Shepherd P., Hawkins W., Costa E. Fast structural analysis of concrete thin-shells
   using deep learning. *Computers and Structures* 320 (2026) 108042.
2. ConcreteShellFEA dataset, University of Bath, [doi:10.15125/BATH-01519](https://doi.org/10.15125/BATH-01519).
3. Lu L. et al. *Comput. Methods Appl. Mech. Eng.* 393 (2022) 114778 (POD-DeepONet).
4. Eckart C., Young G. *Psychometrika* 1 (1936) 211-218.

## Acknowledgements

The dataset and the baseline models are from Pollet et al. (University of Bath). Parts of the
code were written and refactored with the help of Claude (Anthropic).
