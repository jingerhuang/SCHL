# SCHL — PGSN: Physics-Guided Semi-supervised Siamese Network

Code for the manuscript

> **Semi-supervised contrastive learning for formation heterogeneity characterization from dipole acoustic logging**
> Yuhao Li, Fantong Kong, Yuyao Wen, Xinyu Zhang, Qi'an Huang, Shihan Zhang, Chuang Hei
> *Computers & Geosciences* (submitted, 2026)

PGSN maps a single dipole-array acoustic full-waveform record of shape `8 × 400` to a
continuous **relative heterogeneity coefficient** `f`. Training uses *ordered pairs*
`(x_a, x_b)` that carry only a ranking constraint ("heterogeneity increases" or "no
change"), so no absolute heterogeneity label is required. A shared Siamese encoder predicts
`ln f` for both records of a pair, and the relative change is

```
R = f_b / f_a ,        ln R = ln f_b − ln f_a ,       f = exp(ln f) > 0 .
```

Pairs from increasing heterogeneity should give `R > 1`, approximately unchanged pairs
should give `R ≈ 1`. The physical prior that hydraulic fracturing increases formation
heterogeneity supplies these ordering constraints; a domain-adversarial branch and
MC-dropout pseudo-labelling make training semi-supervised. At inference only the shared
encoder is kept, so a single record `x(z)` yields `f(z)` and a continuous profile along the
wellbore.

## Headline results (from the manuscript)

| Evaluation | Result |
|---|---|
| Held-out simulated levels (`k = 0.2, 0.4, 0.6, 0.8`; 32 lithology–fluid combinations) | Pearson `r` between `f` and prescribed `k` positive for all 32 combinations, range 0.765–0.982, mean **0.893 ± 0.059** |
| Held-out field well X3 | AUPRC **0.801 ± 0.064**; Otsu threshold `R = 2.6` |
| Ablation (mean AUPRC) | full **0.801**; w/o domain 0.781; w/o augmentation 0.779; w/o semi-supervision 0.740; w/o physics prior layer **0.689** |
| Baselines (mean AUPRC) | PGSN is higher than Transformer, SE-ResNet and ResNet-1D by **0.070**, **0.126** and **0.211** |
| Attribution | integrated gradients / occlusion: direct arrivals and coda both contribute |

Model size: the single-signal encoder has **557,217** parameters
(`encoder_dim=96`, 4 hybrid blocks, `signal_length=400`).

## Method at a glance

- **Physics prior layer** (`LightweightPhysicsExtractor`): 8 raw receiver channels →
  **56** parameter-free acoustic attributes (raw waveform, 21-sample moving RMS, Hilbert
  envelope, log-envelope derivative, instantaneous frequency, log envelope, squared
  envelope — 7 groups × 8 channels).
- **Shared encoder** (`SharedEncoder`): 1×1 conv stem + learnable positional embedding →
  96 channels → 4 `HybridEncoderBlock`s (depthwise dilated conv k=7/d=2 → 4-head
  self-attention, RMSNorm → SwiGLU FFN with hidden size 256; LayerScale 0.1, stochastic
  depth 0 → 0.1) → avg+max fusion pool (192 → 96) → SE-style channel gate (96 → 24 → 96) →
  scalar head → `ln f`.
- **Domain-adversarial branch**: GRL + MLP source-domain classifier on the latent `h`
  (training only).
- **Loss** (`CombinedLoss`): contrastive-ranking `L_ct` with `d = (R−1)²` and margin
  `m`; asymmetric push-away `L_ps` (`softplus(−ln R)` for positives, SmoothL1 on `ln R`
  for negatives); domain cross-entropy `L_dm`; branch-wise depth smoothness `L_sm,a`,
  `L_sm,b` (field wells only).
- **Semi-supervised pseudo-labels**: MC dropout (`n_forward = 2`); high-mean/low-variance
  samples become pseudo-positive, low-mean/low-variance pseudo-negative (about 10 % and
  35 %); their weight ramps up during training.
- **Training / selection**: gradient clipping 1.0, AdamW, model selection on validation
  AUPRC only, early stopping patience 15, test well never used for selection or HPO.

## Repository layout

```
SCHL/
├── pgsn/                    # core package (the model used in the paper)
│   ├── config.py            #   TrainConfig: defaults = Appendix-B optimised hyperparameters
│   ├── model.py             #   PhysicsGuidedSiameseNet, SharedEncoder, LightweightPhysicsExtractor,
│   │                        #   HybridEncoderBlock, AdaptiveFusionPool, ChannelGate, DomainClassifier
│   ├── loss.py              #   CombinedLoss + MC-dropout pseudo-label generation
│   ├── dataset.py           #   LabeledDataset / UnlabeledDataset (one .npy file = one domain)
│   ├── train.py             #   semi-supervised training entry point
│   ├── evaluate.py          #   per-well R / f curves
│   ├── single_signal_model.py  # split shared encoder out of a checkpoint -> single_encoder.pth; inference wrapper
│   ├── metrics.py           #   well-wise macro AUPRC (and normalised AUPRC used for selection)
│   ├── lr_scheduler.py      #   cosine restarts with warm-up
│   ├── noise_augmentation.py#   vectorised waveform augmentation
│   └── compat.py            #   load checkpoints written by the earlier `v1/` layout
├── notebooks/               # model demo + one-simulation-combination example
│   ├── 01_model_tour.ipynb
│   └── 02_simulation_example.ipynb
├── experiments/             # ablation + baselines (ResNet-1D, SE-ResNet, Transformer, energy-difference)
├── attribution/             # integrated gradients, Grad×Input, occlusion analysis
├── cross_validation/        # leave-one-well-out cross-validation and domain-shift analysis
├── hpo/                     # Optuna TPE hyperparameter search
├── figures/                 # paper figure scripts: f/R depth curves, k–f correlation
├── visualization/           # plotting helpers and a common palette
├── seismic/                 # array acoustic processing utilities (STC, dispersion)
├── preprocessing/           # raw data preparation scripts (field / simulation / mixed / Toow)
├── legacy/                  # old utilities not used in the paper
├── well_alias.py            # well-name anonymisation helper (public fallback)
├── data/                    # NOT tracked – see data/README.md
├── requirements.txt
├── CITATION.cff
└── LICENSE                  # MIT
```

## Data

The field logging data are proprietary and are not distributed; simulated data are available
from the corresponding author on reasonable request. **One simulation combination — shale
saturated with natural gas, all 11 heterogeneity levels — is included** under
`data/preprocess/simulation/页岩_天然气/` for testing (see `notebooks/02_simulation_example.ipynb`).
In brief:

- **Simulation**: 8 lithologies × 4 pore fluids = 32 combinations, 11 equally spaced
  prescribed heterogeneity levels `k = 0…1` per combination (`k = 0` is homogeneous).
  `k = 0.2/0.4/0.6/0.8` are held out for testing, the remaining seven levels build the
  training pairs. Records are 8 ms long, resampled to 0.036 ms (400 samples) and
  zero-padded; the forward model couples solid mechanics, borehole-fluid acoustics and
  Darcy flow.
- **Field**: co-located pre-/post-fracturing dipole array records with independent
  fractured-interval interpretations; splits by well (X1/X5/X6 train, X2/X4 validation,
  X3 test).
- **Pair construction**: simulation — lower `k` → `x_a`, higher `k` → `x_b` (positive),
  same-level self-pairs (negative); field — pre → `x_a`, post → `x_b`, interpreted fractured
  intervals positive, non-fractured negative; unlabelled pairs of training wells feed the
  semi-supervised stage.
- **Dynamic augmentation**: channel dropout, amplitude-dependent noise (σ₀ = 0.005),
  random amplitude scaling [0.95, 1.05], time warping, time jitter (±5 samples),
  frequency-band masking.

See [`data/README.md`](data/README.md) for the directory layout and array formats.

## Installation

```bash
git clone https://github.com/jingerhuang/SCHL.git
cd SCHL
pip install -r requirements.txt        # Python >= 3.9, PyTorch >= 2.0
# optional: optuna (hpo/), streamlit (preprocessing/label_tool.py)
```

## Usage

Place the data under `data/` (see `data/README.md`), then from the repository root:

```bash
# 1) Train PGSN with the hyperparameters reported in the paper (defaults in pgsn/config.py)
python pgsn/train.py
#    useful flags: --epochs 200 --lr 5e-5 --batch_labeled 128 --patience 15 --output <dir> --cpu

# 2) Extract the single-signal encoder from the trained checkpoint
python pgsn/single_signal_model.py \
    --checkpoint pgsn/outputs/best_model.pth \
    --output     pgsn/outputs/single_encoder.pth --test

# 3) Single-record inference
python - <<'PY'
import torch
from pgsn.single_signal_model import load_single_encoder
enc = load_single_encoder('pgsn/outputs/single_encoder.pth', device='cpu')
x   = torch.randn(4, 8, 400)          # (batch, receiver channel, time sample)
f   = enc.get_f(x)                    # f = exp(ln f) > 0
print(f.squeeze(-1))
PY
```

Other experiment scripts (all read `data/` and write to their own `outputs/`):

```bash
python experiments/run_ablation_baseline.py --baseline all   # ablations + baselines (--quick for a smoke run)
python attribution/run_attribution.py --ckpt pgsn/outputs/best_model.pth --data_dir data
python cross_validation/cross_validate.py                    # leave-one-well-out
python hpo/hpo_search.py --n-trials 50 --epochs 30           # Optuna TPE search
python figures/fr_depth_curves.py                            # f/R depth curves per well
python figures/k_f_correlation.py                            # k-f correlation analysis
```

## Notebooks

- `notebooks/01_model_tour.ipynb` — model walk-through (no data): default configuration,
  parameter count (557,217 encoder parameters), the 8 → 56-channel physics prior layer, the
  encoder output `ln f`, and the terms of `CombinedLoss`.
- `notebooks/02_simulation_example.ipynb` — the included simulation example (shale–natural
  gas, 11 heterogeneity levels): array records at different `k` and the late-window (coda)
  energy versus `k`.

Training and field evaluation are run with the scripts above on the data under `data/`.

## Trained weights

`pgsn/outputs/` contains the model used in the manuscript:

| File | Content |
|---|---|
| `best_model.pth` | full PGSN checkpoint (shared encoder, domain classifier, `TrainConfig`, validation AUPRC) |
| `single_encoder.pth` | shared encoder extracted from it for single-record inference (`load_single_encoder`) |
| `final_config.json` | `TrainConfig` of the final run |

They were produced by `pgsn/train.py` with the default configuration and can be loaded
directly: `load_single_encoder("pgsn/outputs/single_encoder.pth")`. The checkpoint was
saved by the earlier `v1/` layout and is loaded through `pgsn.compat.load_checkpoint`.

## Data formats

- **Labeled sample**: `.npy` object array, each item
  `[pre_waveform(8×400), post_waveform(8×400), label]`; `label > 0.5` = fractured interval
  (positive pair), `label < 0.5` = non-fractured (negative pair), `label < 0` = excluded
  from pair supervision.
- **Unlabeled sample**: `.npy` object array `(N, 2)` or dense array `(N, 2, 8, 400)`; only
  pre/post are used.
- Each `.npy` file is one **domain** (one field well, or one `lithology_fluid` simulation
  combination); the domain id feeds the domain-adversarial and smoothness losses.
- Waveforms are 8-channel dipole array records, 36 μs sampling, 400 samples. The model input
  is `concat[pre(8ch), post(8ch)] → (B, 16, 400)`; each record is normalised by its maximum
  absolute amplitude before the encoder.

## Paper figure / table → script

| Manuscript item | Script |
|---|---|
| Fig. 5 simulated array records for the shale–oil model at different `k` | `figures/plot_shale_oil_waveform_kf.py` |
| Fig. 6 dynamic waveform augmentation examples | `visualization/plot_noise_augmentation.py` |
| Figs. 7–8 `f` distributions and `f–k` correlations at the held-out levels | `figures/k_f_correlation.py` (`correlation_report.csv`) and the companion `plot_*.py` scripts |
| Fig. 9 ablation and baseline AUPRC on X3 | `experiments/run_ablation_baseline.py` + `experiments/visualize_ablation_results.py` |
| Fig. 10 field-test well: logs, slowness, `f`/`R` | `figures/fr_depth_curves.py`, `visualization/AUPRC_show.py`, `pgsn/evaluate.py` |
| Figs. 11–12 waveform attribution | `attribution/run_attribution.py` |
| Table 3 hyperparameter ranges / optimised values | `hpo/` (search) + `pgsn/config.py` (values) |

## Reproducibility notes

- **Hyperparameters**: `TrainConfig` defaults equal the optimised values of Appendix B
  (learning rate 4.00×10⁻³, weight decay 7.75×10⁻³, dropout 0.169, λ_sm,a = 0.397,
  λ_sm,b = 0.429, λ_ct = 0.789, λ_ps = 0.441, λ_dm = 0.212, λ_GRL = 0.528, margin *m* = 0.395,
  push scale *α* = 7.27, p_top = 0.099, p_bottom = 0.352, simulation ratio 0.50).
  Epochs 300, batch sizes 128 (labelled) / 256 (unlabelled), warm-up 5 epochs, cosine restarts
  T₀ = 30, T_mult = 2, gradient clipping 1.0, early stopping patience 15, AdamW, seed 2024720707.
- **Model selection** uses only the validation AUPRC (macro over validation wells); the test
  well is never used for model selection or hyperparameter search.
- **Test split**: hold-out field well X3; simulated levels k = 0.2/0.4/0.6/0.8 are held out.
- **Checkpoints** saved by the earlier `v1/` layout contain a pickled `v1.config.TrainConfig`;
  load them through `pgsn.compat.load_checkpoint` (default in this release), which aliases
  `v1.*` to `pgsn.*` automatically.

## Citation

```bibtex
@article{li2026formationheterogeneity,
  title  = {Semi-supervised contrastive learning for formation heterogeneity characterization from dipole acoustic logging},
  author = {Li, Yuhao and Kong, Fantong and Wen, Yuyao and Zhang, Xinyu and Huang, Qi'an and Zhang, Shihan and Hei, Chuang},
  year   = {2026},
  note   = {Manuscript}
}
```

See also `CITATION.cff`. Methods cited in the code: Siamese/contrastive learning
(Hadsell et al., 2006), domain-adversarial training (Ganin et al., 2016), MC dropout
(Gal & Ghahramani, 2016), Optuna/TPE (Akiba et al., 2019), Otsu thresholding (Otsu, 1979),
integrated gradients (Sundararajan et al., 2017).

## License

MIT — see [LICENSE](LICENSE).

## Contact

- Email: liyuhao2024@163.com
- GitHub: [jingerhuang](https://github.com/jingerhuang)
- Repository: [https://github.com/jingerhuang/SCHL](https://github.com/jingerhuang/SCHL)
