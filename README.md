# ALICE-ML: ML jet response in a Pb-Pb-like background

Goal: model the jet response, pp jet pT -> pT of the same jet after embedding into a soft background, with ML (and later quantum ML), to build response matrices without embedding and to study unfolding. Method and first results: `Presentations/local-presentation-any.pdf` (ALICE weekly meeting, kept outside git).

Hard Pythia 8 pp events (5.36 TeV since 2026-12-03, before 13.6 TeV; HardQCD) are mixed with N soft-QCD pp events (N = 20, 60, 100). Anti-kT R = 0.4 jets are clustered with FastJet before and after mixing and matched. XGBoost and a VAE + MLP model are compared with a cone estimate.

Toolchain: Pythia 8.317, FastJet 3.5.1, ROOT 6.30 (C++) for generation, jet finding, QA plots and event display; Python (uproot, scikit-learn, XGBoost, PyTorch) for ML.

- [STRUCTURE.md](STRUCTURE.md): every file, inputs and outputs, data files and formats, where hard and soft parts are plotted.
- [CODE_REVIEW.md](CODE_REVIEW.md): physics and ML issues by severity with file:line references, what was fixed, proposed next steps, references.

## Layout

```
ml/          Python: config, models, embedding surrogate (embedding_surrogate.py), jet pT regression (jet_pt_regression.py)
ml/legacy/   earlier MLP / VAE / CNN pipeline (pre 2026-12-02) and its plotting script
sim/         C++: Pythia generators, ROOT event classes, dataset builders, Makefile
macros/      ROOT macros: hard vs soft QA plots, 3D event display
slurm/       COSMOS (LUNARC) job scripts
config/      env.sh.example -> copy to env.sh (git-ignored)
pp_simulations/, Presentations/   local data and slides (git-ignored)
```

## Setup

```bash
cp config/env.sh.example config/env.sh     # edit paths for your machine
source config/env.sh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Paths resolve in this order: command-line flag, environment variable, repository default.

| Variable | Used by | Default |
|---|---|---|
| `ALICE_ML_DATA` | Python `--input` lookup, SLURM | `<repo>/pp_simulations` |
| `ALICE_ML_OUTPUT` | Python `--outdir`, SLURM | `<repo>/output` |
| `PP_HARD_FILE`, `PP_SOFT_FILE` | dataset builders, QA macro | set in `config/env.sh` |
| `N_SOFT` | soft events per hard event | 20 |
| `PYTHIA_PREFIX`, `FASTJET_PREFIX` | build, `LD_LIBRARY_PATH` | set in `config/env.sh` |

## Build (C++)

```bash
source config/env.sh
make -C sim                     # libRootEvent.so, ml_dataset, cosmos_dataset, randomcone_dataset
make -C sim pp_hard pp_soft     # Pythia generators
```

`sim/Makefile` uses `root-config` and `fastjet-config`. The C++ changes were syntax-checked against stub headers, not compiled against ROOT and FastJet; build once before production.

## Run

```bash
# 1. Events: nEvents, output prefix, seed
sim/pp_hard 1000000 pp_hard 12345
sim/pp_soft 1000000 pp_soft 67890

# 2. ML dataset: hard file, soft file, output, N_soft
sim/ml_dataset $PP_HARD_FILE $PP_SOFT_FILE $ALICE_ML_DATA/ml_dataset20.root 20

# 3. Hard vs soft particle QA (ROOT)
root -l -b -q -e 'gSystem->Load("sim/libRootEvent.so");' -e '.L macros/data_quality.cc' \
     -e 'data_quality("'$PP_HARD_FILE'", "'$PP_SOFT_FILE'", "output")'

# 4. LEGO event displays: jets in the hard event alone and with N = 20, 60, 100 soft events
#    (needs FASTJET_PREFIX; optional PLOT_HELPERS = folder with plotFuncs.h)
macros/run_jet_lego.sh auto            # or a list of hard-event indices: macros/run_jet_lego.sh 63,352

# 5. ML
python ml/bdt_residual.py --input ml_dataset20.root
python ml/train_vae.py    --input ml_dataset20.root

# Quick test on a subsample
python ml/train_vae.py --input ml_dataset20.root --max-entries 50000 --epochs 200 --stage2-epochs 200
```

### ML embedding: pp jet -> jet in the Pb-Pb-like event (main study)

```bash
make -C sim response_dataset               # needs FastJet with the area tools (fastjettools)
sim/run_response_dataset.sh 100            # -> $ALICE_ML_DATA/response_dataset/response_dataset_N100.root, 1M hard events, 9 jobs
sim/run_response_dataset.sh -120           # N uniform in [1, 120] per event -> response_dataset_Nmix120.root
python ml/embedding_surrogate.py --input response_dataset/response_dataset_N100.root
#   --jets all        every pp jet with pT > 5 GeV/c instead of the analysis jet (output tag ..._alljets)
#   --target scaled   learn y / (sigma_bkg sqrt(pi R^2)) instead of y (output tag ..._scaled)
#   --train-frac f    use a fraction f of the training events (training-size study)
python ml/embedding_surrogate_summary.py   # compares the background levels, training-size study, embedding CPU cost
python ml/embedding_surrogate_plots.py --tag response_dataset_N100   # redraw the figures of one run, no training
```

The goal of the project is to learn the outcome of embedding, P(pT_PbPb | pT_pp, jet features, event features), from an
embedded sample and to generate response matrices without embedding (the code keeps the name "surrogate"). `sim/response_dataset.cc` writes one row per pp jet
(anti-kT R = 0.4, charged particles, |eta| < 0.9, pT > 0.15 GeV/c, jets with pT > 5 GeV/c in |eta| < 0.5) with its
properties (multiplicity, leading-particle fractions, girth, pTD, mass, constituents), the properties of the background
event alone (N soft events: rho, sigma, multiplicity, summed pT, one random cone) and the closest jet of the embedded
event within DeltaR < 0.2 (pT_raw, area, rho, pT_sub = pT_raw - rho A). By default `ml/embedding_surrogate.py` uses
one pp jet per event, the analysis jet (`is_truth_ana`: among the pp jets with pT >= 30 GeV/c and |eta| < 0.5, the one
with the highest leading-constituent pT), and learns the
response y = pT_sub - pT_pp of the found jets and the probability to find the jet, with random-cone smearing and the
binned embedding response as baselines and a Gaussian MLP, a mixture density network, a conditional normalising flow
(rational-quadratic spline) and a diffusion model, then compares distributions, response matrices, calibration (PIT),
the folded spectrum and the generation time with the test embedding. The statistical floor of every metric is the
mean distance between 20 pairs of resampled ideal models; the response-matrix TV is averaged over the columns weighted
with their test jets. Results of the earlier all-jets runs are kept in `output/embedding_surrogate_alljets/`.

### Earlier study: jet pT regression, reco jet -> true pp jet pT (inverse direction)

```bash
make -C sim jet_dataset                    # needs FastJet with the area tools (fastjettools)
sim/run_jet_dataset.sh 60                  # -> $ALICE_ML_DATA/jet_dataset/jet_dataset_N60.root, 1M hard events, 9 jobs
sim/run_jet_dataset.sh -120                # N uniform in [1, 120] per event -> jet_dataset_Nmix120.root
python ml/jet_pt_regression.py --input jet_dataset/jet_dataset_N60.root     # area baseline, XGBoost, MLP, VAE + MLP, PFN
python ml/jet_pt_summary.py                # compares the datasets
```

`sim/jet_dataset.cc` clusters the hard event alone (pp jets: anti-kT R = 0.4, charged particles, |eta| < 0.9,
pT > 0.15 GeV/c, jets in |eta| < 0.5), embeds it into N random soft events (disjoint soft pools for train / validation /
test), reclusters with active areas and estimates rho. It keeps one analysis jet per event: the jet with the highest
leading-constituent pT among the jets with pT_raw >= 30 GeV/c (the same definition on the pp jets gives the truth
analysis jet), matched to the closest pp jet within DeltaR < 0.2. `ml/jet_pt_regression.py` trains every model on the
residual pT_true - (pT_raw - rho A) of the matched analysis jets with MSE, Huber, MAE and Gaussian NLL losses and
natural or flat pT weights, plots learning curves, bias and resolution vs pT_true and the losses vs
dpT = pT_raw - rho A - pT_true, and applies the models to the UE-only analysis jets for the selection study.
It supersedes `bdt_residual.py` and `train_vae.py`, which use the generator-level soft pT in the cone as an input and
predict the embedded jet pT.

The analysis note (`docs/analysis_note/analysis_note.tex`) describes the ML-embedding study with every step, cut,
formula and model. Since 2026-12-03 it lives in its own repository, `nepeivodaRS/alice-ml-analysis-note` (private,
linked to Overleaf), cloned into `docs/analysis_note/` (ignored here):
`git clone https://github.com/nepeivodaRS/alice-ml-analysis-note docs/analysis_note`. `python docs/analysis_note/make_tables.py` copies the latest
figures and numbers from `output/`, then `latexmk -pdf analysis_note.tex` in `docs/analysis_note/`. The full note on
the inverse study is the version at commit 723f5d4. The bibliography follows the thesis workflow: Zotero is the source
of truth, and `docs/analysis_note/references.bib` is the Better BibLaTeX auto-export of the Zotero collection
`ALICE-ML - jet embedding surrogate/workflow/cited` (do not edit it by hand; add a reference to that collection and
cite its citation key). `bibstyle.tex` holds the biblatex setup copied from the thesis.

The 13.6 TeV datasets `ml_dataset{20,60,100}.root` were deleted on 2026-12-03; `bdt_residual.py` and `train_vae.py` need a regenerated dataset (step 2). `ml/legacy/train_nn.py` runs on the old files.

Every Python script accepts `--input`, `--tree`, `--outdir`, `--max-entries`, `--seed`, `--show` (`-h` for help). Plots go to `--outdir` as PNG; `--show` opens windows.

On COSMOS, submit from the repository root: `sbatch slurm/pp_hard.sh`, `sbatch slurm/ml_dataset.sh`, `sbatch slurm/BDT_job.sh`, `sbatch slurm/nn_job.sh`.

## History

Branch `restructure` starts from upstream `main` (d97fa9f, github.com/aniani123ani/ALICE-ML):

1. reorganisation: moves and verbatim copies of the COSMOS-only sources, no content edits
2. configurable paths and bug fixes (listed in CODE_REVIEW.md)
3. documentation

`git diff HEAD~2 HEAD~1` shows every code change.
