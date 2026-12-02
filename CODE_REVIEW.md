# Code review

Reviewed: upstream `main` at d97fa9f (github.com/aniani123ani/ALICE-ML), the COSMOS snapshot `pp_simulations/` (sources, `ml_dataset{20,60,100}.root`, `cosmos_dataset.root`, SLURM logs) and the presentation `Presentations/local-presentation-any.pdf`. Line numbers refer to branch `restructure`. Python scripts were run on subsamples after the changes; the C++ was syntax-checked only.

Severity: **Critical** -- invalidates the current results for the stated goal. **Major** -- biases the physics or limits what the study can claim. **Minor** -- correctness or reproducibility at the margin.

## Goal of the study

From the presentation: learn the **jet response**, original pp jet pT -> reconstructed pT of the same jet in a Pb-Pb-like environment (hard pp event + N soft pp events), so that response matrices can be built with ML/QML instead of embedding, then study unfolding. Steps 1-4 on the slides match the code: `pt_jet = PT_PPTruth`, `pt_soft_sum` from the added background around the original jet axis, target `PT_PbPbTruth`, cone estimate `PT_PPTruth + pt_soft_sum`.

Predicting `PbPbtruth` from `ppTruth` is therefore the intended forward direction, and `ppTruth` as an input is legitimate: it is the "true" axis of the response matrix.

## Summary

The existing results do not test response modelling. `pt_soft_sum` is the background pT inside this particular jet, known only after embedding. Given it, `PbPbtruth = ppTruth + pt_soft_sum` holds up to clustering back-reaction, and XGBoost reproduces this formula:

| Dataset | XGBoost RMSE (SLURM log, 3 features) | RMSE of `ppTruth + pt_soft_sum`, no ML | RMS of the full response delta pT = PbPbtruth - ppTruth | Same after subtracting the mean |
|---|---|---|---|---|
| N = 20 | 2.04 GeV | 1.92 GeV | 14.8 GeV | 6.1 GeV |
| N = 60 | 3.46 GeV | 3.44 GeV | 42.1 GeV | 10.5 GeV |
| N = 100 | 4.84 GeV | 4.89 GeV | 69.3 GeV | 13.6 GeV |

Columns 3-5 are computed from the ROOT files. The response is a shift of 13.5 / 40.7 / 67.9 GeV with fluctuations of 6-14 GeV RMS. The models are given the fluctuation of each jet as an input (`pt_soft_sum`), so they learn only the 2-5 GeV back-reaction. That is why the "cone subtraction" and the XGBoost have the same width in `comparison.png`. A response model must produce the 6-14 GeV fluctuations itself, without per-jet knowledge of the background.

## Critical

**C1. `pt_soft_sum`, `pt_soft_sum_R06` and `avg_sums` are oracle features.**
`sim/ml_dataset.cc:194` and `:198` sum only particles from the added soft events inside dR < 0.4 and dR < 0.6 of the pp-jet axis, using the generator label. `sim/randomcone_dataset.cc:213` builds random cones from soft particles only. Each needs the embedding the model is meant to replace, and none of these labels exists in data. All ML scripts use them (`ml/bdt_residual.py:30-35`, `ml/train_vae.py:29-34`, `ml/legacy/train_nn.py`).
Fix: inputs that exist without embedding. For the jet: pT_true, leading constituent pT, number of constituents, area, angularities or the constituent list [1, 2]. For the environment: event-level descriptors of the background that would be measured in Pb-Pb (rho = median pT/A of kT jets, total multiplicity, N) [3, 4]. The model then has to learn P(delta pT | jet, environment).

**C2. Point regression cannot give a response matrix.**
All models minimise MSE to `PbPbtruth` and return one number per jet, the conditional mean. A response matrix needs the conditional distribution P(pT_reco | pT_true), whose width is the 6-14 GeV above. Even the VAE is used as a deterministic regressor (see m5).
Fix: a model that outputs a distribution. Options in increasing effort: quantile regression (XGBoost `reg:quantileerror`), mixture density network, conditional VAE that generates delta pT given (pT_true, environment) and is trained on delta pT reconstruction, conditional normalising flow. Validate with delta pT distributions per pT_true bin, the response matrix itself and a closure test against the embedding truth, which this simulation provides for free.

**C3. Naming and the inverse use case.**
`sim/ml_dataset.cc:147-148` set `ppTruth` and `pt_jet` to the same `ppJet.pt()` (verified equal on every entry). In `ml/bdt_residual.py:42-45` the "reconstructed" reference `pt_reco` is the truth pp jet pT. Correct for the forward response, wrong for background subtraction, where the input must be the embedded jet and the target `ppTruth`. Two names for one quantity invite exactly that mix-up later.
Fix: one branch `pt_jet_truth`, one `pt_jet_embedded`, and state the direction in each script.

## Major

**M1. Particle level does not match ALICE charged-jet analyses.**
`RootTrack::init` (`sim/hera.h:50-60`) keeps every final-state particle at all eta, neutral and charged, including neutrinos. The dataset builders take no eta or charge cut. Jets are accepted to |eta| < 2 (`sim/ml_dataset.cc:146`); 73 % of the jets in `cosmos_dataset.root` have |eta| > 0.5. The data-quality slide shows charged particles only, while training uses all particles.
Fix: charged particles with |eta| < 0.9 and pT > 0.15 GeV/c, jets with |eta| < 0.9 - R, applied in the dataset builder.

**M2. Jet pT threshold below pTHatMin.**
`sim/pp_hard.cc:63` sets pTHatMin = 40 GeV, the jet cut is 30 GeV (`sim/ml_dataset.cc:145`). 17 % of the jets lie at 30-40 GeV, where the spectrum is sculpted by the generation cut.
Fix: jet pT > ~50 GeV, or generate in pTHat bins / with `PhaseSpace:bias2Selection` and carry `RootEvent::weight` into training and histograms.

**M3. Soft events are reused across train and test.**
Each accepted hard event takes the next N soft events with wrap-around (`sim/ml_dataset.cc:170-173`). With 1M soft events and ~600k accepted jets, each soft event is used ~12 (N = 20), ~36 (N = 60) and ~60 times (N = 100). A random split (`ml/train_vae.py:38-50`, `ml/bdt_residual.py:55-63`) puts the same background configurations into training and test.
Fix: separate soft-event index ranges for train / validation / test, or more soft events, or random draws within each range.

**M4. Leading jet only; matching ignores pT.**
`hardJets[0]` only; the closest embedded jet within dR < 0.2 is taken (`sim/ml_dataset.cc:227`) with no pT or shared-constituent requirement. Failed matches are dropped silently, which removes the large-fluctuation tail. The red-circled low-pT, large-negative-residual populations on the slides are such mismatches or jets split by the background.
Fix: count the failures; match by the pT fraction of the pp-jet constituents found in the embedded jet.

**M5. Gaussian fits are biased.**
`norm.fit` on residuals cut to [-5, 5] GeV (`ml/bdt_residual.py:292-294`, `ml/train_vae.py:434`, `ml/bdt_randomcones.py`, `ml/legacy/plot_nn.py`) fits an untruncated Gaussian to truncated data, so sigma is underestimated and depends on the window. The widths quoted on the comparison slides carry this bias, and the histograms are far from Gaussian.
Fix: mean, RMS and quantile width (half of the 16-84 % interval) per pT_true bin; if a core width is wanted, a binned likelihood fit (`TH1::Fit`) in a window set relative to the RMS.

**M6. Existing datasets do not match the current code.**
`ml_dataset{20,60,100}.root` predate `pt_soft_sum_R06`, so `ml/bdt_residual.py` and `ml/train_vae.py` cannot run on them. The upstream results were produced from a file at the previous student's laptop path. Regenerate after the C1/M1-M4 decisions, not before.

**M7. Background model.**
Hard and soft events are both pp at 13.6 TeV (`sim/pp_hard.cc:52`, `sim/pp_soft.cc:50`, `SoftQCD:nonDiffractive`). N = 100 minimum-bias events give dNch/deta of roughly 700, below central Pb-Pb (~2000 at 5.02 TeV), and the pp soft spectrum lacks flow and the harder Pb-Pb background spectrum. Fine for method development; for Pb-Pb conclusions use a heavy-ion generator for the background (Pythia Angantyr, or a thermal toy with v2) or real Pb-Pb events. The event display prints 5.02 TeV (`macros/alice_detec.C:1139, 1180`).

## Minor

**m1.** `macros/alice_detec.C:726` draws jet-tree entry 0 with hard event 0 and soft events 0-19. Correct only because `event_id` of entry 0 is 0; other entries need `GetEntry(event_id)` and the matching soft offset.

**m2.** `sim/randomcone_dataset.cc:134` `TRandom3(0)` seeds from the clock; cones cover |eta| < 1.6 while particles span all eta.

**m3.** `ml/bdt_randomcones.py:61` `learning_rate=1.0` for XGBoost; typical is 0.05-0.3.

**m4.** `ml/bdt_randomcones.py` scores the cone estimate on the full dataset and the BDT on the test set.

**m5.** VAE design (`ml/models.py:44-68`, `ml/train_vae.py`). `outputlayer` maps the decoder output to one number trained against `PbPbtruth`, so the decoder never reconstructs the inputs: the model is a regressor with a stochastic bottleneck, not a generative model of the data or of the response. With `reduction="sum"` the MSE term is ~N_train x (GeV)^2 and dwarfs the KL term, so the latent space is barely regularised. Stage 2 trains `SimpleMLP` on the latent means to predict the same target the latent was already trained for. Targets are not standardised. Re-purposed as a conditional VAE (C2), this code is the closest thing in the repository to a response generator.

**m6.** `ml/legacy/`: the 1D CNN applies Conv1d to 3 unrelated scalars, so it is an MLP with tied weights; a CNN or set/graph network fits a constituent list or an eta-phi image.

**m7.** `macros/data_quality.cc`: axis settings applied to `hHardN`/`hSoftN` on the pT, eta and phi canvases (e.g. `:320, 350`); phi plots have a fixed maximum of 400 (`:372`) for a distribution near 36 per rad.

**m8.** `cosmos_dataset.root` holds two cycles of `jets` (autosave from the run that segfaulted, `cosmos_dataset_4356839.out`); ROOT and uproot take the complete one.

## Fixed on branch `restructure`

| Where | Problem | Fix |
|---|---|---|
| all Python | hard-coded `/home/m26_an6685te/...`, `/home/ateymour/...` and bare file names | `ml/config.py`: `--input`, `--outdir`, env vars |
| `sim/*.cc` | hard-coded input/output files, N fixed in source | command-line arguments |
| `macros/*` | hard-coded input files and output location | macro arguments |
| `slurm/*.sh` | `$HOME/thesis/...`, stray prompt text in `cosmos_dataset.sh` | `config/env.sh`, `set -euo pipefail` |
| `sim/pp_hard.cc`, `pp_soft.cc` | seed = `TTimeStamp::GetTime()` = HHMMSS, repeats every day | seed from full timestamp or argument; nEvents and output as arguments |
| `ml/bdt_residual.py` | cone RMSE compared ppTruth with ppTruth + pt_soft_sum, which is the RMS of pt_soft_sum (~14 GeV at N = 20) | compared with PbPbtruth, on the BDT test sample |
| `ml/models.py` | CNN commented out at the class line only; its body sat inside `loss_function` after `return` | restored as a class |
| `ml/train_vae.py` | targets not moved to the device (fails on CUDA) | moved |
| `ml/train_vae.py` | latent interpolation labelled decoder outputs as `pt_jet`, `pt_leading`, `pt_soft_sum` | labelled as decoder outputs |
| `ml/train_vae.py` | 1000-row tables and per-epoch prints | tail and every 100 epochs |
| `ml/legacy/` | VAE scored with the MLP predictions; MLP loss written to the VAE file; CNN loss summed plus averaged; CNN histories appended to VAE lists; CNN test loader shuffled against `pp_truth_test`; scaler fitted per split; missing `import torch.nn.functional as F` | fixed |
| `ml/*.py` | `plt.show()` blocks batch jobs | Agg backend, PNG to `--outdir`, `--show` flag |

Not changed on purpose: the dataset definition, features and targets (C1-C3, M1-M4, M7). These need your decision and a regeneration.

## Proposed next steps

1. Fix the model target: P(delta pT | pT_true, jet, environment), with inputs available without embedding (C1, C2).
2. One dataset builder (merge `ml_dataset.cc`, `cosmos_dataset.cc`, `randomcone_dataset.cc`): ALICE charged-particle selection (M1), jet area via `AreaDefinition`, event rho and multiplicity of the soft environment, pp-jet constituent features, embedded-jet pT as the target, separate soft pools per split (M3), matching diagnostics (M4), weights if pTHat-binned (M2).
3. Baselines: mean shift + Gaussian smearing with the measured delta pT width, and the embedding truth response matrix. ML must reproduce the embedding response; the comparison metric is the response matrix and an unfolding closure test, not the per-jet RMSE.
4. Then quantile XGBoost and a conditional VAE as the first two distributional models.

## References

1. R. Haake, C. Loizides, *Machine learning based jet momentum reconstruction in heavy-ion collisions*, Phys. Rev. C 99, 064904 (2019), [arXiv:1810.06324](https://arxiv.org/abs/1810.06324).
2. ALICE Collaboration, *Measurement of the radius dependence of charged-particle jet suppression in Pb-Pb collisions at 5.02 TeV*, Phys. Lett. B 849, 138412 (2024), [arXiv:2303.00592](https://arxiv.org/abs/2303.00592).
3. M. Cacciari, G. P. Salam, *Pileup subtraction using jet areas*, Phys. Lett. B 659, 119 (2008), [arXiv:0707.1378](https://arxiv.org/abs/0707.1378).
4. M. Cacciari, G. P. Salam, G. Soyez, *The catchment area of jets*, JHEP 04 (2008) 005, [arXiv:0802.1188](https://arxiv.org/abs/0802.1188).
5. ALICE Collaboration, *Measurement of event background fluctuations for charged particle jet reconstruction in Pb-Pb collisions at 2.76 TeV*, JHEP 03 (2012) 053, [arXiv:1201.2423](https://arxiv.org/abs/1201.2423).
6. ALICE Collaboration, *Charged jet cross sections and properties in proton-proton collisions at 7 TeV*, Phys. Rev. D 91, 112012 (2015), [arXiv:1411.4969](https://arxiv.org/abs/1411.4969).
7. T. Mengel et al., *Interpretable machine learning methods applied to jet background subtraction in heavy-ion collisions*, Phys. Rev. C 108, L021901 (2023), [arXiv:2303.08275](https://arxiv.org/abs/2303.08275).
8. P. Berta, M. Spousta, D. W. Miller, R. Leitner, *Particle-level pileup subtraction for jets and jet shapes*, JHEP 06 (2014) 092, [arXiv:1403.3108](https://arxiv.org/abs/1403.3108).
