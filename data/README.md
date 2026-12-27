# Data

The datasets are **not** redistributed in full. One simulation combination is included as
a runnable example (see "Included example" below); the rest is available only as described
here.

* **Field data** (dipole array acoustic waveforms, pre-/post-fracturing) are proprietary and
  cannot be released. Well names are anonymised as `X1`–`X7`.
* **Simulated data** (32 lithology–fluid combinations × 11 prescribed heterogeneity levels)
  are available from the corresponding author on reasonable request.

## Included example

One simulation combination — shale saturated with natural gas (`页岩_天然气`), all 11
prescribed heterogeneity levels — is included so that the repository can be tested:

```
data/preprocess/simulation/页岩_天然气/页岩_天然气_0.0.npy … 页岩_天然气_1.0.npy
```

Each file is an `8 × 400` array (8 receivers × 400 samples at 36 µs; samples after index 221
are zero padding). This is the preprocessed waveform produced from the raw
`页岩_天然气_<k>.csv`. `notebooks/02_simulation_example.ipynb` works on this bundle; the
other 31 combinations are not distributed.

## Expected layout

`pgsn/config.py` resolves the data root to `<repository>/data` by default. Any other location
can be used by passing a JSON config (`python pgsn/train.py --config_file my_config.json`)
with a different `data_root`. The scripts under `experiments/`, `attribution/`,
`cross_validation/`, `figures/` and `preprocessing/` read the same root.

```
data/
├── trainDatas/      labeled training pairs        (*.npy, one file per well / simulation combo)
├── validateDatas/   labeled validation pairs      (*.npy)
├── testDatas/       labeled test pairs            (*.npy; hold-out well X3, held-out k levels)
├── no_label/        unlabeled pairs for the semi-supervised stage (*.npy)
├── field/           raw field records per well (csv/xtf + deep.json)   -> preprocessing/field_preprocess.py
├── simulation/      simulated waveforms  <lithology>_<fluid>_<k>.csv   -> preprocessing/simulation_preprocess.py
├── preprocess/      intermediate arrays (simulation/, simulation_sorting/, field/, mixed/, toow/)
└── toow/            Toow text files                                     -> preprocessing/toow_preprocess.py
```

## Array formats

| File | Content |
|---|---|
| `trainDatas/*.npy`, `validateDatas/*.npy`, `testDatas/*.npy` | object array of `N` items, each `(pre, post, label)`: `pre`/`post` are `8 × 400` float32 waveforms (8 receivers, 400 samples at 36 µs); `label > 0.5` = fractured interval (positive pair), `label < 0.5` = non-fractured (negative pair), `label < 0` = not used for pair supervision |
| `no_label/*.npy` | object array `(N, 2)` with `(pre, post)`, or dense array `(N, 2, 8, 400)` |

* One `.npy` file = one **domain** (a field well, or one `lithology_fluid` simulation
  combination); the file stem is the domain name and the domain id drives the
  domain-adversarial loss and the per-well smoothness loss.
* Recorded depth order is preserved inside each file (required by the smoothness loss).
* Simulation files are named `<lithology>_<fluid>.npy` (Chinese lithology names such as
  `砂岩_水.npy` in the original data); field files are named `<well>_<direction>_<i>.npy`
  (e.g. `X3_主方向_0.npy`).

## Splits used in the manuscript

* Simulated: levels `k = 0.2, 0.4, 0.6, 0.8` held out for testing; the other seven levels
  (`0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0`) form the training pairs.
* Field: `X1, X5, X6` train, `X2, X4` validate, `X3` test. All labeled and unlabeled
  records of a well stay in the same subset.

## Preparing the data

The scripts in `preprocessing/` document how the raw records were converted into the `.npy`
pairs (`simulation_preprocess.py` → `simulation_sorting_preprocess.py`,
`field_preprocess.py`, `mixed_field_simulation.py`, `extract_field_fracture_data.py`).
They were run under Windows and keep relative paths such as `..\data\field`; adjust the
path separators on other platforms.

## Anonymisation

The mapping between real well names and `X1..Xn` is withheld. `well_alias.py` at the
repository root provides the public fallback used by the figure and evaluation scripts
(consistent `X1..Xn` labels, simulation names left unchanged).
