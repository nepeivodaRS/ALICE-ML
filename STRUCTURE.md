# Project structure

Goal (from `Presentations/local-presentation-any.pdf`): model the jet response, original pp jet pT -> reconstructed jet pT in a Pb-Pb-like background, with ML and quantum ML, to build response matrices without embedding and then unfold.

## Pipeline

```
 sim/pp_hard.cc  (HardQCD, pTHat > 40 GeV, 5.36 TeV)      sim/pp_soft.cc (SoftQCD:nonDiffractive)
        |                                                      |
        v                                                      v
 pp_hard<timestamp>.root  tree "t", branch "events"     pp_soft<timestamp>.root
        |                                                      |
        +---------------------------+--------------------------+
                                    |
          sim/ml_dataset.cc | sim/cosmos_dataset.cc | sim/randomcone_dataset.cc
          anti-kT R=0.4 on hard event -> leading jet "ppJet" (pT > 30, |eta| < 2)
          add next N soft events -> recluster -> match within dR < 0.2 -> "PbPbtruth"
                                    |
                                    v
          ml_dataset{20,60,100}.root (tree "t")   cosmos_dataset.root (tree "jets")
                                    |                         |
               +--------------------+---------+               |
               v                              v               v
     ml/bdt_residual.py                  ml/train_vae.py  macros/alice_detec.C
     (XGBoost + cone estimate)           (VAE + MLP)      (3D event display)
```

`macros/data_quality.cc` reads the two Pythia files directly and compares hard and soft particle spectra.

## Event model

- **Hard event**: Pythia 8, pp at 5.36 TeV (13.6 TeV before 2026-12-03), `HardQCD:all`, pTHatMin = 40 GeV, random seed per run (`sim/pp_hard.cc`).
- **Soft event**: Pythia 8, pp at 5.36 TeV, `SoftQCD:nonDiffractive` (`sim/pp_soft.cc`, otherwise identical to `pp_hard.cc`).
- **"Particles"**: every final-state particle (`RootTrack::init`, `sim/hera.h:50`), with no charge, eta or pT selection. Neutrinos included.
- **Mixed event**: hard event + the next N soft events read sequentially from the soft file, with wrap-around. N = 20, 60, 100 in the existing datasets. The names `PbPb...` refer to this mixed pp + N soft events, not to real Pb-Pb.

## Files

### ml/ (Python)

| File | Was | Does | Reads | Writes |
|---|---|---|---|---|
| `config.py` | new | path resolution, common CLI flags, saving figures | env vars | |
| `models.py` | `Models.py` | `SimpleMLP` (8-8-1), `Encoder`/`Decoder`/`VAE` (4 inputs, latent 8, `outputlayer` maps the decoder output to one number), `loss_function` (summed MSE to the target + KL), 1D `CNN` (unused) | | |
| `train_vae.py` | `Baseline.py` | stage 1: VAE trained to predict PbPbtruth from (pt_jet, pt_leading, pt_soft_sum, pt_soft_sum_R06); stage 2: `SimpleMLP` on the latent means; split 80/15/5 | dataset with `pt_soft_sum_R06` | `vae_model.pth`, two history CSVs, 6 PNGs |
| `bdt_residual.py` | `BDT Model with plots.py` | **current XGBoost analysis**. Learns delta = PbPbtruth - pt_jet from the 4 features; compares with the cone estimate ppTruth + pt_soft_sum | dataset with `pt_soft_sum_R06` | `baseline_residual`, `xgboost_residual`, `cone_residual`, `comparison` PNGs |
| `jet_pt_regression.py` | new | **jet pT regression, reco jet -> true pp jet pT.** rho A baseline, XGBoost, MLP, VAE + MLP (unsupervised VAE on the jet features, MLP on its latent means), PFN / Deep Sets on constituents. Target pT_true - pT_sub; losses MSE, Huber, MAE, Gaussian NLL; natural or flat pT weights. XGBoost runs in a child process (its OpenMP runtime deadlocks with torch's on macOS) | `jet_dataset_*.root` | `output/jet_pt_regression/<tag>/`: `results.json`, `summary.txt`, `parts/`, PNG + PDF plots |
| `embedding_surrogate.py` | new | **ML embedding, pp jet -> embedded jet.** Learns p(y given pp jet and background event), y = pT_sub - pT_pp (or y / (sigma_bkg sqrt(pi R^2)) with `--target scaled`), and the matching efficiency, for the analysis jet of each event (`--jets all`: every pp jet above 5 GeV/c). Baselines: random-cone smearing in rho_bkg deciles, binned embedding response; models: Gaussian MLP, mixture density network, conditional normalising flow (affine + rational-quadratic spline), flow on pT + event only, DDPM diffusion. Evaluation: distributions in pT_pp bins (W1, KS, quantiles), response matrices with efficiency (total variation weighted with the jets per column, statistical floor from 20 resampled pairs), PIT calibration, feature dependence, decomposition of y, folded spectrum, generation time | `response_dataset_*.root` | `output/embedding_surrogate/<tag>/`: `results.json`, `summary.txt`, `test_samples.npz`, PNG + PDF plots |
| `embedding_surrogate_plots.py` | new | figures of one run, redrawn from `results.json` and `test_samples.npz` without training (`--tag response_dataset_N100`); called at the end of `embedding_surrogate.py` | `output/embedding_surrogate/<tag>/` | PNG + PDF plots in the same folder |
| `plot_style.py` | new | common figure style of the ML-embedding plots: drawn at the printed width of the analysis note (16.5 cm), Libertinus Serif from TeX Live, one legend below the panels, model colours and names | - | - |
| `embedding_surrogate_summary.py` | new | compares the models across background levels (fixed-N models and the mixed-N model in slices of N), the training-size study, embedding CPU time from the production logs | `results.json` files, `response_dataset/logs` | `output/embedding_surrogate/summary/` |
| `jet_pt_summary.py` | new | compares `jet_pt_regression.py` results across datasets | `results.json` files | `output/jet_pt_regression/summary/`: `table.md`, `vs_rho`, `vs_pt_all_N` |
| `bdt_randomcones.py` | `test1 BDT for new changes.py` | direct XGBoost with `avg_sums` (two random cones) instead of `pt_soft_sum` | `bdt_dataset_randomcones.root` (never produced) | 4 PNGs |
| `legacy/train_nn.py`, `legacy/models_v1.py` | `Baseline.py`, `Models.py` at 28e0db4 | MLP, VAE with regression head, 1D CNN on 3 features | `ml_dataset*.root` | `.npz` files |
| `legacy/plot_nn.py` | `plot.py` | plots for the legacy pipeline | `.npz` above | 9 PNGs |

### sim/ (C++)

| File | Does |
|---|---|
| `pp_hard.cc`, `pp_soft.cc` | Pythia generators (hard QCD / soft QCD), write `RootEvent` per event. Args: `[nEvents] [output_prefix] [seed]` |
| `RootEvent.h/.cc`, `RootDictLinkDef.h` | ROOT classes `RootTrack` (phi, eta, y, pT, pid), `RootJet`, `RootEvent` (Q2, W2, x, yev, nMPI, weight, tracks, jets) and their dictionary. From Pythia example main144 |
| `hera.h` | `RootTrack::init` and `RootEvent::init` implementations (keep all final-state particles) plus an MPI-veto UserHook. Included by `pp_hard.cc` |
| `hera.cc` | Pythia HERA photoproduction example (main144). Template only, not used |
| `ml_dataset.cc` | builds the ML dataset. Args: `[hard] [soft] [out] [N]`. Output tree `t`: `pt_jet`, `pt_leading`, `pt_soft_sum`, `pt_soft_sum_R06`, `ppTruth`, `PbPbtruth` |
| `jet_dataset.cc` | dataset for the jet pT regression. Args: `hard soft out N firstHard lastHard [seed] [--all-particles]`, N < 0 draws N uniformly in [1, \|N\|]. Charged particles in \|eta\| < 0.9 (pT > 0.15) by default; every pp jet with pT > 5 GeV/c and \|eta\| < 0.5, embedded in N random soft events from a split-dependent pool (hard event i: i % 20 < 14 train, < 17 validation, else test; soft pools 0-70 %, 70-85 %, 85-100 %); reco jets with active area, rho from kT R = 0.2 jets; match within dR < 0.2. Tree `jets`: reco inputs (`rho`, `pt_raw`, `area`, `pt_sub`, `n_const`, `mean_pt`, `girth`, `ptd`, `lead[10]`, constituents `c_pt`, `c_deta`, `c_dphi`), labels (`pt_true`, `c_is_soft`, `soft_pt_in_jet`, `shared_frac`, `dr`, ...), `split`, `matched` (plus one unmatched reco jet per event, `matched` = 0) |
| `run_jet_dataset.sh` | runs `jet_dataset` in parallel chunks and merges them with `hadd`. Args: `N [nHard] [nChunks] [nParallel]` |
| `response_dataset.cc` | **dataset of the ML embedding**: one row per pp jet (pT > 5 GeV/c, abs(eta) < 0.5) with jet properties and constituents, background-event properties (rho, sigma, multiplicity, summed pT, one random cone, from the N soft events alone) and the closest embedded jet within DeltaR < 0.2 searched at any eta (pT_raw, area, rho, pT_sub, shapes, soft pT in the jet). Same seeds, splits and disjoint soft pools as `jet_dataset.cc`. Args: `hard.root soft.root out.root N firstHard lastHard [seed]` |
| `run_response_dataset.sh` | runs `response_dataset` in parallel chunks and merges them. Args: `N [nHard] [nChunks] [nParallel]` |
| `cosmos_dataset.cc` | same physics as `ml_dataset.cc` (without `pt_soft_sum_R06`), adds event_id and eta/phi of the pp jet and the matched mixed jet for the event display. Output tree `jets` |
| `randomcone_dataset.cc` | variant with `avg_sums` = mean pT in two random non-overlapping R = 0.4 cones (from `test BDT for new changes.cc`) |
| `Makefile` | new standalone build |
| `Makefile.examples` | original Pythia examples Makefile from COSMOS, reference only |

### macros/ (ROOT)

| File | Does | Output |
|---|---|---|
| `data_quality.cc` | **hard vs soft particle QA**: per-event normalised pT, eta, phi and multiplicity distributions of charged particles, hard (blue) and soft (red) side by side | `event_quality_1..4.png` (pT, eta, phi, multiplicity) |
| `alice_detec.C` | **3D event display (TEve)**: charged particles with |eta| < 0.9 as helices in B = 0.5 T, hard particles red, soft yellow; cones for the pp jet and the matched mixed jet | interactive; `pp_simulations/detector.png` is a screenshot |
| `jet_lego.C` (+ `run_jet_lego.sh`) | **LEGO event displays** (eta, phi, summed pT per 0.1 x 0.1 cell) of anti-kT R = 0.4 jets, legend with jet pT and leading-particle pT: hard event alone and with the N = 20, 60, 100 soft events that `ml_dataset.cc` embeds for it (same bookkeeping, checked against `ml_dataset{20,60,100}.root`). One colour per truth jet; embedded jets keep the colour of the truth jet they match (DeltaR < 0.2), soft constituents in a lighter shade; grey = other hard particles, light grey = UE. Second set (`_ana_`): only jets passing the analysis selection (pT >= 30 GeV/c, |eta| < 2) in each panel, UE-only jets above the cut in khaki. `auto` picks a dijet, a three-jet and a high-pT event | `output/jet_lego/jet_lego_ev<i>_[ana_]{truth,N20,N60,N100,overview}.{pdf,png}`, `jet_lego_ev<i>_ana_note.{pdf,png}` (compact overview for the analysis note), `jet_lego_summary.txt` |

The first two macros are the scripts that plot the soft and hard parts. The jet-level split (pp jet pT vs soft pT inside the cone, and the residuals) is plotted by `ml/bdt_residual.py`.

### slurm/

`pp_hard.sh`, `pp_soft.sh`, `ml_dataset.sh`, `cosmos_dataset.sh`, `data_quality.sh`, `BDT_job.sh` (XGBoost), `nn_job.sh` (VAE + MLP), plus `_common.sh` which sources `config/env.sh`. Submit from the repository root.

## Data files (pp_simulations/, git-ignored)

| File | Size | Content |
|---|---|---|
| `pp_hard1795130386226349000.root`, `pp_soft1795168745814539000.root` | 15 GB / 7.6 GB, on the Mac only | 1M hard / 1M soft Pythia events, tree `t`, branch `events` (`RootEvent`). Needed to rebuild any dataset. An older `pp_hard.root` (15 GB) is also there |
| `ml_dataset20.root` | 21.6 MB | tree `t`, 596 175 jets, N = 20 (all three files lack `pt_soft_sum_R06`) |
| `ml_dataset60.root` | 21.4 MB | tree `t`, 593 683 jets, N = 60 |
| `ml_dataset100.root` | 21.3 MB | tree `t`, 590 731 jets, N = 100 |
| `cosmos_dataset.root` | 48.7 MB | tree `jets`, cycle 2 = 596 175 jets (N = 20, identical physics to `ml_dataset20`); cycle 1 = 351 120 jets from a ROOT autosave |
| `*.png` | | results of the last runs: `comparison.png` (N = 20), `comparison60.png`, `*_residual.png`, `event_quality_*.png`, `detector.png` |
| `*.out`, `*.err` | | SLURM logs. `BDT_4372141/4378032` = N = 60, `4378115` = N = 100, `4378947` = N = 20. `cosmos_dataset_4356839` segfaulted at exit |
| `ml_dataset`, `cosmos_dataset`, `pp_hard`, `libRootEvent.so`, `RootDict*` | | binaries and generated dictionary built on COSMOS |
| `Makefile`, `Makefile.inc` | | Pythia build files with the previous student's COSMOS paths |

The N value of each `ml_dataset*.root` file was inferred from the mean added pT (13.5, 40.7, 67.9 GeV, linear in N), since the file names were set by hand.

### Branches (tree `t`)

| Branch | Definition |
|---|---|
| `ppTruth` | pT of the leading anti-kT R = 0.4 jet of the hard event |
| `pt_jet` | identical to `ppTruth` (same assignment in the code; checked on all entries) |
| `pt_leading` | pT of the leading constituent of the pp jet |
| `pt_soft_sum` | scalar pT sum of soft-event particles within dR < 0.4 of the pp-jet axis (uses the generator label "soft") |
| `pt_soft_sum_R06` | same within dR < 0.6 (new upstream, not in the existing ROOT files) |
| `PbPbtruth` | pT of the jet in the mixed event closest to the pp jet, dR < 0.2 |
