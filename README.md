# POD-DeepONet surrogates for thin concrete shells: MLP and CNN branches

Pollet et al. [1] built a dataset of 20,000 thin concrete shells analysed with finite elements
(FE) and trained neural networks to predict their stresses and buckling factor. This repository
applies POD-DeepONets [3] to the same data: the stress field is written in a basis of 64 POD
modes (principal component analysis of the training stress fields), and a network predicts the
64 coefficients of each shell. Two versions share this basis and differ only in the network that
reads the shell, the branch:

- **MLP branch**: an MLP reads the four design parameters and 8 shape coefficients.
- **CNN branch**: the paper's CNN reads the 99 x 99 height map of the shell and the four design
  parameters.

Both predict the three principal stress fields more accurately than the paper's best models on
every stress measure, and the buckling factor with a lower average error.

## Results

Test set: 4,000 shells never used for training or model selection. Lower is better.

| | POD-DeepONet, MLP branch | POD-DeepONet, CNN branch | Pollet et al., best MLP | Pollet et al., best CNN |
|---|---|---|---|---|
| Stress MAE (kPa), σ1 / σ2 / σ3 | 1.37 / 1.44 / 2.18 | **1.34 / 1.38 / 1.90** | 1.69 / 1.81 / 2.46 | 1.72 / 1.82 / 2.41 |
| Stress RMSE (kPa), σ1 / σ2 / σ3 | 3.38 / 3.93 / 4.35 | **3.14 / 3.39 / 3.72** | 6.26 / 8.20 / 7.68 | 6.26 / 8.21 / 7.32 |
| Peak-stress MAPE (%), σ1 / σ2 / σ3 | 0.24 / **0.17** / 0.13 | **0.22 / 0.17 / 0.10** | 0.30 / 0.51 / 0.16 | 0.30 / 0.51 / 0.17 |
| Stress relative L2 (%) | 0.197 | **0.173** | | |
| Buckling MAPE (%) | 0.187 | **0.186** | 0.269 | 0.302 |
| Buckling MAPE, 5 % lowest factors (%) | **0.337** | 0.729 | 0.609 | 0.546 |
| Buckling RMSE | 0.120 | **0.077** | 0.119 | 0.243 |

**MLP branch.** The average stress error (MAE) is 11 to 20 % lower than the paper's best model,
the RMSE about half, and the peak error on σ2 three times lower. The buckling MAPE is 30 % lower,
and 45 % lower on the 5 % lowest buckling factors, which matter most for design. 33.9 M
parameters, 200 epochs, 8.1 minutes on a Tesla T4.

**CNN branch.** On stresses it is level with the MLP branch, slightly ahead on most measures.
With the exact POD coefficients (the best a 64-mode basis can do), both would reach 0.116 %: the
two bases are equivalent, and the gap comes from the branches. Two points:

- **The training recipe mattered more than the architecture.** With the paper's constant
  learning rate and early stopping, the same CNN stayed at 0.322 % relative L2, with a training
  loss jumping between epochs. The recipe of the MLP branch (cosine decay of the learning rate,
  gradient clipping, a fixed 200 epochs) brought it to 0.173 %.
- **Buckling.** The average error equals the MLP version's, but the 5 % lowest buckling factors
  are predicted twice less accurately (0.729 vs 0.337 %). The buckling CNN predicts the buckling
  factor with a mean squared error, which weighs absolute errors; the MLP version predicts
  log(λ / E), which turns them into relative errors.

Stress CNN: 3.5 M parameters; buckling CNN: 0.76 M; 200 epochs, about 16 minutes each on a Tesla
T4. The numbers and figures come from the executed notebooks
[`notebooks/pod_deeponet_colab.ipynb`](notebooks/pod_deeponet_colab.ipynb) (MLP branch) and
[`notebooks/cnn_deeponet_colab.ipynb`](notebooks/cnn_deeponet_colab.ipynb) (CNN branch).

<p align="center"><img src="results/figures/predicted_vs_FE.png" width="100%"></p>

*MLP branch: predicted vs FE buckling factor and peak stresses |σ1|, |σ2|, |σ3| (kPa), 4,000 test
shells. The same plot for the CNN branch is `results/figures/cnn_predicted_vs_FE.png`.*

<p align="center"><img src="results/figures/sigma3_median_shell.png" width="100%"></p>

*MLP branch: σ3 on the median test shell (ranked by relative L2 error), plan view: FE, prediction
and error (kPa). The error stays within ±70 kPa for stresses reaching -25,000 kPa.*

<p align="center">
  <img src="results/figures/don_pod64_loss_curves.png" width="48%">
  <img src="results/figures/cnn_pod64_loss_curves.png" width="48%">
</p>

*Training and validation losses with the MLP branch (left) and the CNN branch (right): they stay
close, so neither model overfits.*

## Method

**Data.** Square concrete shells on four corner columns, described by four parameters: span
(2-10 m), height-to-span ratio (1/12-1/8), thickness-to-span ratio (1/150-1/50) and Young's
modulus (27-44 GPa). For each shell, a FE analysis gives the principal stresses σ1 ≥ σ2 ≥ σ3 at
each of the 134,724 nodes of a mesh shared by all shells, and the buckling factor. One shell
holds about 800,000 values, so the preprocessing keeps 8,192 randomly chosen nodes (6 % of the
mesh), the same for every shell, after checking that the coordinates, stresses and parameters
of each row belong to the same shell. It also keeps the 99 x 99 height map of each shell, seen
from the top. The split is the paper's: 12,800 training (64 %), 3,200 validation (16 %) and 4,000
test shells (20 %). Training shells fit the networks and the PCA bases; validation shells pick
the best model; test shells are used once, at the end.

**POD-DeepONet.** A DeepONet writes its output as a sum of products of two networks: a branch,
which reads the input (here the shell) and outputs p coefficients, and a trunk, which reads a
position and outputs p basis functions over the nodes. A POD-DeepONet [3] replaces the learned
trunk by fixed POD modes, computed once from the training outputs; the branch can be any network,
and it is the only part that is trained.

| | Branch (reads the shell) | Trunk (basis over the nodes) |
|---|---|---|
| DeepONet | any network | learned MLP |
| POD-DeepONet | any network | fixed POD modes |
| MLP branch (this repository) | MLP on 12 numbers | 64 POD modes |
| CNN branch (this repository) | CNN on the height map and 4 numbers | 64 POD modes |

Each stress field is a vector of 24,576 values (8,192 nodes x 3 stresses). From the training
shells, PCA computes the mean field and the modes φk, ordered from the most to the least
important, and any field is written as the mean plus the first r modes:

$$\mathbf{s}(\boldsymbol{\mu}) \approx \bar{\mathbf{s}} + \sum_{k=1}^{r} c_k(\boldsymbol{\mu})\,\boldsymbol{\varphi}_k,
\qquad c_k = \boldsymbol{\varphi}_k^{T}(\mathbf{s} - \bar{\mathbf{s}})$$

With r = 64, the branch predicts 64 coefficients instead of 24,576 values; the paper's MLP and
CNN use the same idea with 49 modes. For both branches, the basis is fitted on the same training
shells with the same method. The buckling factor is a single number: it is predicted by a
separate small network, not by a DeepONet.

**MLP branch.** A second PCA, on the node coordinates, gives 8 shape coefficients. 12
standardised inputs: the 4 parameters and the 8 shape coefficients. The branch copies the paper's
stress network (3 hidden layers of 4,096 neurons) and outputs the 64 POD coefficients; a small
second network (3 layers of 128 neurons) predicts log(λ / E) rather than the buckling factor λ,
because λ is proportional to E and the logarithm turns errors into relative errors. Training
minimises the mean squared error of both outputs with Adam (learning rate 10⁻³, cosine decay to
10⁻⁵, batches of 128, 200 epochs); the model with the lowest validation error is kept.

**CNN branch.** The branch is the paper's stress CNN (Section 2.3.2, Table 6): four layers of
[convolution (4 kernels of 7 x 7), ReLU, pooling (3 x 3)] on the height map, a linear layer to 15
image features, to which the 4 standardised parameters are added, then 4 hidden layers of 1,024
neurons and the 64 coefficients. The buckling factor comes from the paper's buckling CNN (3 layers
of 9 x 9 kernels, Tanh, 29 image features, 4 hidden layers of 256 neurons), trained separately.
Both are trained with the mean squared error and Adamax (Table 6: learning rate 10⁻² and batches
of 256 for stresses, 10⁻⁴ and 32 for buckling), 200 epochs. Points the paper leaves open, and the
choices made here:

- convolution and pooling with stride 1 and no padding, as the paper's equations imply (with the
  usual stride-3 pooling the image becomes smaller than the kernel);
- max pooling (Table 6 does not say max or mean);
- 64 POD modes, as for the MLP branch;
- inputs and the buckling factor standardised with training statistics;
- the training recipe of the MLP branch: a cosine decay of the learning rate down to 10⁻⁵,
  gradient clipping at 1 and a fixed number of epochs, instead of the paper's early stopping.

## How to run

Training needs a GPU. The simplest path is to prepare the data once on your computer, then
train or evaluate on [Google Colab](https://colab.research.google.com), which gives a free GPU.
Evaluating the trained models also works on a normal computer, without a GPU.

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
| `TRAIN` (MLP branch), `CNN_TRAIN` (CNN branch) | `False`: download the trained models of the reported runs; `True`: train them again (GPU) |
| `EVALUATE`, `CNN_EVALUATE` | `True`: compute the test errors and the figures |

then run:
```bash
python main.py
```

| Step | Writes | Time |
|---|---|---|
| 1. preprocess | `cache/cache_training.pt`, `cache_validation.pt`, `cache_testing.pt` | the longest step; it prints its progress |
| 2. MLP branch: train | `runs/don_pod64_best.pt`, `don_pod64_history.json`, `don_pod64_loss_curves.png` | about 8 min on a T4 GPU |
| 2. or download | `runs/don_pod64_best.pt` (145 MB) | a few seconds to minutes |
| 2. evaluate | `results/don_pod64_results.json`, `results/figures/` | a few minutes, on a CPU or a GPU |
| 3. CNN branch: train | `runs/cnn_pod64_best.pt`, `cnn_buck_best.pt`, their histories and loss curves | about 16 min each on a T4 GPU |
| 3. or download | `runs/cnn_pod64_best.pt`, `cnn_buck_best.pt` | a few seconds |
| 3. evaluate | `results/cnn_results.json`, `results/figures/cnn_*` | a few minutes, on a CPU or a GPU |

The evaluation steps print the tables comparing the models with the paper; they should match the
one above. To evaluate only, the testing split is enough at step 1: `preprocess_cache(RAW_DATA,
CACHE, splits=("testing",))`.

**On Colab.** Upload the `cache/` folder to your Google Drive, open a notebook with a GPU
(**Runtime → Change runtime type → T4 GPU**) and run, cell by cell:
```python
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/wilngk/shell-pod-deeponet.git
%cd shell-pod-deeponet
!cp -r /content/drive/MyDrive/<your folder>/cache .
```
```python
from pod_deeponet.train import run_training, run_cnn_training
from pod_deeponet.evaluate import evaluate, evaluate_cnn
run_training("cache", "runs", "don_pod64")                                      # MLP branch
evaluate("runs/don_pod64_best.pt", "cache", "results")
run_cnn_training("cache", "runs")                                               # CNN branch
evaluate_cnn("runs/cnn_pod64_best.pt", "runs/cnn_buck_best.pt", "cache", "results")
!cp -r results runs /content/drive/MyDrive/<your folder>/     # Colab erases its disk at the end
```

**The trained models.** `don_pod64_best.pt` (MLP branch) is attached to the
[v1.0 release](../../releases/tag/v1.0), and `cnn_pod64_best.pt` and `cnn_buck_best.pt` (CNN
branch) to the [v1.1 release](../../releases/tag/v1.1). `main.py` downloads them when
`TRAIN = False` and `CNN_TRAIN = False`; they can also be downloaded by hand from the release
pages (**Assets**).

**Choosing the amount of data.** `preprocess_cache(..., limit=n)` keeps the first n shells of
each split, and `run_training(..., n_train=n)` or `run_cnn_training(..., n_train=n)` trains on
the first n training shells of the full caches, which avoids reading the raw files again.

## Repository layout

| File | Content | Step |
|---|---|---|
| `main.py` | settings and the steps; the only file to run | all |
| `pod_deeponet/preprocess.py` | `preprocess_cache`: raw files → caches, with the order check | 1 |
| `pod_deeponet/data.py` | `load_split` (with the height maps for the CNN branch), `node_coords` | 2, 3 |
| `pod_deeponet/pod.py` | `fit_pca`, `project`, `fit_basis`, `encode`, `reconstruct`, `decode_buckling`; for the CNN branch: `fit_stress_basis`, `fit_cnn_inputs`, `encode_cnn`, `decode_buckling_cnn` | 2, 3 |
| `pod_deeponet/model.py` | `build_mlp`, `ShellPODDeepONet` (MLP branch); `ShellCNN` and the paper's settings `STRESS_CNN`, `BUCK_CNN` | 2, 3 |
| `pod_deeponet/train.py` | `train_model`, `run_training`, `save_model`, `load_model`, `download_checkpoint`; `train_cnn`, `run_cnn_training`, `save_cnn`, `load_cnn` | 2, 3 |
| `pod_deeponet/metrics.py` | MAE, RMSE, peak MAPE, buckling MAPE; the paper's values | 2, 3 |
| `pod_deeponet/plotting.py` | the figures | 2, 3 |
| `pod_deeponet/evaluate.py` | `evaluate` (MLP branch), `evaluate_cnn` (CNN branch): test errors vs the paper, figures | 2, 3 |
| `notebooks/pod_deeponet_colab.ipynb` | the executed notebook of the MLP-branch run | record |
| `notebooks/cnn_deeponet_colab.ipynb` | the executed notebook of the CNN runs | record |
| `results/` | test errors and figures of the reported runs | record |

Every file starts with a short comment on what it contains. Output files are named after the
run: `don_pod64` (MLP branch, 64-mode POD basis), `cnn_pod64` (CNN branch, 64-mode POD basis)
and `cnn_buck` (buckling CNN).

## Limitations

- **Nodes.** Errors are measured on 8,192 of the 134,724 nodes, and a peak stress here is the
  maximum over these nodes. The paper's measures may use another set of nodes, so the
  comparison with the paper is close but not exactly like for like. The comparison between the
  two branches is exact: same nodes, same split, equivalent bases.
- **One run per model.** An earlier run of the MLP branch, with a previous version of the
  notebook, reached 0.17 % relative L2 instead of 0.197 %. The CNN branch's 0.173 % lies inside
  that range, so the two branches are best described as comparable on stresses; several seeds
  of each would be needed to rank them. Small gaps, such as the buckling RMSE of the MLP branch
  and the paper's MLP, are not meaningful either.
- **Buckling CNN.** The 5 % lowest buckling factors are predicted less accurately than by the
  MLP version and the paper's CNN; predicting log(λ / E) instead of λ is the next step to test.
- **Scope.** Linear FE analyses only, and the test shells come from the same parameter ranges
  as the training shells: extrapolation outside these ranges has not been tested.

## References

1. Pollet M., Shepherd P., Hawkins W., Costa E. Fast structural analysis of concrete thin-shells
   using deep learning. *Computers and Structures* 320 (2026) 108042.
2. ConcreteShellFEA dataset, University of Bath, [doi:10.15125/BATH-01519](https://doi.org/10.15125/BATH-01519).
3. Lu L. et al. *Comput. Methods Appl. Mech. Eng.* 393 (2022) 114778 (POD-DeepONet).
4. Eckart C., Young G. *Psychometrika* 1 (1936) 211-218.
