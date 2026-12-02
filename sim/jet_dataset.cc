// Jet dataset for ML background subtraction: embedded (reco) analysis jet -> true pp jet pT.
//
// For every hard event:
//   1. particles: charged, |eta| < 0.9, pT > 0.15 GeV/c (ALICE tracks; --all-particles keeps every
//      final-state particle at all eta, as sim/ml_dataset.cc does)
//   2. pp jets: anti-kT R = 0.4 on the hard event, pT > 5 GeV/c, |eta| < kJetEtaMax.
//      Truth analysis jet: among pp jets with pT >= 30 GeV/c, the one with the highest leading constituent pT.
//   3. embedding: N soft events drawn at random from a soft-event pool that depends on the split
//      (train / validation / test pools are disjoint, so no background is shared between splits)
//   4. reco jets: anti-kT R = 0.4 with active area on hard + soft particles; rho = median pT/A of kT
//      R = 0.2 jets (two hardest removed).
//      Reco analysis jet: among reco jets with total pT (no subtraction) >= 30 GeV/c, the one with the
//      highest leading constituent pT. This is the only reco jet used; all others are ignored.
//   5. the reco analysis jet is matched to the closest pp jet (pT > 5 GeV/c) within DeltaR < 0.2.
// Output tree "jets": one entry per event that has a reco or a truth analysis jet. Reco-level inputs
// (available in data) of the reco analysis jet; truth labels: the matched pp jet (target pt_true, 0 if the
// reco jet is UE only, matched = 0) and the truth analysis jet (pt_truth_ana, is_truth_ana = 1 if the
// reco analysis jet is matched to it).
//
// Usage: jet_dataset hard.root soft.root out.root N firstHard lastHard [seed] [--all-particles]
//   N > 0: fixed number of soft events; N < 0: uniform in [1, |N|] per event (mixed background)
//   split by hard-event index: i % 20 < 14 train, < 17 validation, else test

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <TFile.h>
#include <TStopwatch.h>
#include <TTree.h>

#include "fastjet/ClusterSequence.hh"
#include "fastjet/ClusterSequenceArea.hh"
#include "fastjet/Selector.hh"
#include "fastjet/tools/JetMedianBackgroundEstimator.hh"

#include "RootEvent.h"

using namespace fastjet;

namespace {

const double kR = 0.4;
const double kMatchR = 0.2;
const double kTruthPtMin = 5.;   // pp jets used for matching
const double kAnaPtMin = 30.;    // analysis jets: total (reco) or pp jet pT above this
const int kNLead = 10;  // leading constituent pTs stored as scalars

double LeadPt(const PseudoJet &j)
{
  double m = 0.;
  const bool ghosts = j.has_area();  // is_pure_ghost() throws for jets without area
  for (const auto &c : j.constituents())
    if (!ghosts || !c.is_pure_ghost()) m = std::max(m, c.pt());
  return m;
}

// Analysis jet: highest leading constituent pT among jets with pT >= kAnaPtMin; -1 if none.
int AnalysisJet(const std::vector<PseudoJet> &jets)
{
  int best = -1;
  double bestLead = -1.;
  for (size_t j = 0; j < jets.size(); ++j) {
    if (jets[j].pt() < kAnaPtMin) continue;
    const double l = LeadPt(jets[j]);
    if (l > bestLead) {
      bestLead = l;
      best = static_cast<int>(j);
    }
  }
  return best;
}

struct Selection {
  bool allParticles = false;
  double etaMax = 0.9, ptMin = 0.15;
  double jetEtaMax() const { return allParticles ? 2.0 : etaMax - kR; }
  double ghostMaxRap() const { return allParticles ? 3.0 : etaMax; }
};

bool IsCharged(int pid)
{
  switch (std::abs(pid)) {
    case 11: case 13: case 211: case 321: case 2212:
    case 3112: case 3222: case 3312: case 3334:
      return true;
    default:
      return false;
  }
}

bool Accept(const RootTrack &t, const Selection &sel)
{
  if (sel.allParticles) return true;
  return IsCharged(t.pid) && std::abs(t.eta) < sel.etaMax && t.pT > sel.ptMin;
}

PseudoJet Make(double pt, double eta, double phi, int index)
{
  PseudoJet p(pt * std::cos(phi), pt * std::sin(phi), pt * std::sinh(eta), pt * std::cosh(eta));
  p.set_user_index(index);
  return p;
}

// Soft events kept in memory after selection (only a few particles each in ALICE mode).
struct SoftPool {
  std::vector<Long64_t> offset{0};
  std::vector<float> pt, eta, phi;
  Long64_t size() const { return static_cast<Long64_t>(offset.size()) - 1; }
};

SoftPool LoadSoft(TTree *tree, const Selection &sel)
{
  SoftPool pool;
  RootEvent *ev = nullptr;
  tree->SetBranchAddress("events", &ev);
  const Long64_t n = tree->GetEntries();
  for (Long64_t i = 0; i < n; ++i) {
    tree->GetEntry(i);
    for (const auto &t : ev->tracks)
      if (Accept(t, sel)) {
        pool.pt.push_back(t.pT);
        pool.eta.push_back(t.eta);
        pool.phi.push_back(t.phi);
      }
    pool.offset.push_back(static_cast<Long64_t>(pool.pt.size()));
  }
  tree->ResetBranchAddresses();
  return pool;
}

}  // namespace

int main(int argc, char **argv)
{
  if (argc < 7) {
    fprintf(stderr, "usage: %s hard.root soft.root out.root N firstHard lastHard [seed] [--all-particles]\n", argv[0]);
    return 1;
  }
  const int nArg = std::atoi(argv[4]);
  const Long64_t first = std::atoll(argv[5]), last = std::atoll(argv[6]);
  unsigned long seed = 12345;
  Selection sel;
  for (int a = 7; a < argc; ++a) {
    if (!std::strcmp(argv[a], "--all-particles"))
      sel.allParticles = true;
    else
      seed = std::strtoul(argv[a], nullptr, 10);
  }

  TFile *hardFile = TFile::Open(argv[1]);
  TFile *softFile = TFile::Open(argv[2]);
  TTree *hardTree = nullptr, *softTree = nullptr;
  if (hardFile) hardFile->GetObject("t", hardTree);
  if (softFile) softFile->GetObject("t", softTree);
  if (!hardTree || !softTree) {
    fprintf(stderr, "cannot read tree t from %s or %s\n", argv[1], argv[2]);
    return 1;
  }

  TStopwatch clock;
  const SoftPool soft = LoadSoft(softTree, sel);
  printf("soft pool: %lld events, %zu particles, loaded in %.0f s\n", soft.size(), soft.pt.size(), clock.RealTime());
  clock.Continue();
  // Disjoint soft pools per split: [0, 70%) train, [70%, 85%) validation, [85%, 100%) test.
  const Long64_t poolEdge[4] = {0, soft.size() * 70 / 100, soft.size() * 85 / 100, soft.size()};

  RootEvent *hard = nullptr;
  hardTree->SetBranchAddress("events", &hard);

  TFile out(argv[3], "RECREATE");
  TTree tree("jets", "analysis jet per event, pp event embedded in soft events; reco-level inputs and truth labels");
  Long64_t event;
  Int_t split, nSoft, hasReco, matched, nConst, nConstTrue, nCand, isHighestPt, isTruthAna, truthAnaIsHighestPt;
  Float_t rho, ptRaw, area, ptSub, eta, phi, meanPt, girth, ptD, lead[kNLead];
  Float_t ptTrue, etaTrue, leadTrue, dR, sharedFrac, softPtInJet, rhoSoftOnly, ptTruthAna, leadTruthAna;
  std::vector<float> cPt, cEta, cPhi;
  std::vector<int> cSoft;
  tree.Branch("event", &event);
  tree.Branch("split", &split, "split/I");
  tree.Branch("n_soft", &nSoft, "n_soft/I");
  tree.Branch("has_reco", &hasReco, "has_reco/I");
  tree.Branch("matched", &matched, "matched/I");
  tree.Branch("n_cand", &nCand, "n_cand/I");
  tree.Branch("is_highest_pt", &isHighestPt, "is_highest_pt/I");
  // reco level: what a measurement has
  tree.Branch("rho", &rho, "rho/F");
  tree.Branch("pt_raw", &ptRaw, "pt_raw/F");
  tree.Branch("area", &area, "area/F");
  tree.Branch("pt_sub", &ptSub, "pt_sub/F");
  tree.Branch("eta", &eta, "eta/F");
  tree.Branch("phi", &phi, "phi/F");
  tree.Branch("n_const", &nConst, "n_const/I");
  tree.Branch("mean_pt", &meanPt, "mean_pt/F");
  tree.Branch("girth", &girth, "girth/F");
  tree.Branch("ptd", &ptD, "ptd/F");
  tree.Branch("lead", lead, Form("lead[%d]/F", kNLead));
  tree.Branch("c_pt", &cPt);
  tree.Branch("c_deta", &cEta);
  tree.Branch("c_dphi", &cPhi);
  // truth level: labels and diagnostics, never model inputs
  tree.Branch("c_is_soft", &cSoft);
  tree.Branch("pt_true", &ptTrue, "pt_true/F");
  tree.Branch("eta_true", &etaTrue, "eta_true/F");
  tree.Branch("lead_true", &leadTrue, "lead_true/F");
  tree.Branch("n_const_true", &nConstTrue, "n_const_true/I");
  tree.Branch("dr", &dR, "dr/F");
  tree.Branch("shared_frac", &sharedFrac, "shared_frac/F");
  tree.Branch("soft_pt_in_jet", &softPtInJet, "soft_pt_in_jet/F");
  tree.Branch("rho_soft_only", &rhoSoftOnly, "rho_soft_only/F");
  tree.Branch("pt_truth_ana", &ptTruthAna, "pt_truth_ana/F");
  tree.Branch("lead_truth_ana", &leadTruthAna, "lead_truth_ana/F");
  tree.Branch("is_truth_ana", &isTruthAna, "is_truth_ana/I");
  tree.Branch("truth_ana_is_highest_pt", &truthAnaIsHighestPt, "truth_ana_is_highest_pt/I");

  const JetDefinition antikt(antikt_algorithm, kR), kt(kt_algorithm, 0.2);
  const GhostedAreaSpec ghosts(sel.ghostMaxRap(), 1, 0.005);
  const AreaDefinition areaDef(active_area_explicit_ghosts, ghosts);
  const Selector rhoRange = SelectorAbsRapMax(sel.ghostMaxRap() - 0.2) * (!SelectorNHardest(2));
  const Selector jetRange = SelectorAbsEtaMax(sel.jetEtaMax());

  Long64_t nRows = 0, nTruthAna = 0, nMatched = 0, nFound = 0, nFake = 0;
  const Long64_t lastHard = std::min(last, hardTree->GetEntries());
  for (Long64_t i = first; i < lastHard; ++i) {
    hardTree->GetEntry(i);
    event = i;
    const int s = static_cast<int>(i % 20);
    split = s < 14 ? 0 : (s < 17 ? 1 : 2);

    // pp (truth) jets
    std::vector<PseudoJet> hardParts;
    for (const auto &t : hard->tracks)
      if (Accept(t, sel)) hardParts.push_back(Make(t.pT, t.eta, t.phi, static_cast<int>(hardParts.size())));
    ClusterSequence truthSeq(hardParts, antikt);
    const auto truthJets = sorted_by_pt((SelectorPtMin(kTruthPtMin) * jetRange)(truthSeq.inclusive_jets()));
    const int truthAna = AnalysisJet(truthJets);

    // embedding: random soft events from this split's pool, reproducible per (seed, event)
    std::mt19937_64 rng(seed * 1000003ULL + static_cast<unsigned long long>(i));
    nSoft = nArg > 0 ? nArg : std::uniform_int_distribution<int>(1, -nArg)(rng);
    std::uniform_int_distribution<Long64_t> pick(poolEdge[split], poolEdge[split + 1] - 1);
    std::vector<Long64_t> drawn;
    while (static_cast<int>(drawn.size()) < nSoft) {
      const Long64_t k = pick(rng);
      if (std::find(drawn.begin(), drawn.end(), k) == drawn.end()) drawn.push_back(k);
    }
    const int nHard = static_cast<int>(hardParts.size());
    std::vector<PseudoJet> all = hardParts, softOnly;
    for (Long64_t k : drawn)
      for (Long64_t p = soft.offset[k]; p < soft.offset[k + 1]; ++p) {
        all.push_back(Make(soft.pt[p], soft.eta[p], soft.phi[p], static_cast<int>(all.size())));
        softOnly.push_back(all.back());
      }

    ClusterSequenceArea recoSeq(all, antikt, areaDef);
    const auto recoJets = sorted_by_pt(jetRange(recoSeq.inclusive_jets(1.)));
    const int recoAna = AnalysisJet(recoJets);
    if (recoAna < 0 && truthAna < 0) continue;
    ++nRows;

    JetMedianBackgroundEstimator bge(rhoRange, kt, areaDef);
    bge.set_particles(all);
    rho = bge.rho();
    JetMedianBackgroundEstimator bgeSoft(rhoRange, kt, areaDef);  // diagnostic: rho of the soft events alone
    bgeSoft.set_particles(softOnly);
    rhoSoftOnly = bgeSoft.rho();

    // truth analysis jet
    ptTruthAna = truthAna >= 0 ? truthJets[truthAna].pt() : 0.;
    leadTruthAna = truthAna >= 0 ? LeadPt(truthJets[truthAna]) : 0.;
    truthAnaIsHighestPt = truthAna == 0;
    if (truthAna >= 0) ++nTruthAna;

    // reco analysis jet: inputs
    nCand = 0;
    for (const auto &j : recoJets) nCand += j.pt() >= kAnaPtMin;
    hasReco = recoAna >= 0;
    isHighestPt = recoAna == 0;
    cPt.clear(); cEta.clear(); cPhi.clear(); cSoft.clear();
    ptRaw = area = ptSub = eta = phi = meanPt = girth = ptD = softPtInJet = 0.;
    nConst = 0;
    std::fill(lead, lead + kNLead, 0.f);
    if (hasReco) {
      const PseudoJet &j = recoJets[recoAna];
      std::vector<PseudoJet> cons;
      for (const auto &c : j.constituents())
        if (!c.is_pure_ghost()) cons.push_back(c);
      cons = sorted_by_pt(cons);
      ptRaw = j.pt();
      area = j.area();
      ptSub = ptRaw - rho * area;
      eta = j.eta();
      phi = j.phi();
      nConst = static_cast<int>(cons.size());
      double sumPt = 0., sumPt2 = 0., sumPtR = 0.;
      for (const auto &c : cons) {
        const double r = c.delta_R(j);
        sumPt += c.pt();
        sumPt2 += c.pt() * c.pt();
        sumPtR += c.pt() * r;
        const bool isSoft = c.user_index() >= nHard;
        if (isSoft) softPtInJet += c.pt();
        cPt.push_back(c.pt());
        cEta.push_back(c.eta() - j.eta());
        cPhi.push_back(j.delta_phi_to(c));
        cSoft.push_back(isSoft);
      }
      meanPt = nConst ? sumPt / nConst : 0.;
      girth = sumPt > 0 ? sumPtR / sumPt : 0.;
      ptD = sumPt > 0 ? std::sqrt(sumPt2) / sumPt : 0.;
      for (int k = 0; k < kNLead; ++k) lead[k] = k < nConst ? cons[k].pt() : 0.;
    }

    // truth label: closest pp jet within kMatchR of the reco analysis jet
    int best = -1;
    double bestR = kMatchR;
    if (hasReco)
      for (size_t t = 0; t < truthJets.size(); ++t) {
        const double d = truthJets[t].delta_R(recoJets[recoAna]);
        if (d < bestR) {
          bestR = d;
          best = static_cast<int>(t);
        }
      }
    matched = best >= 0;
    isTruthAna = matched && best == truthAna;
    ptTrue = etaTrue = leadTrue = dR = sharedFrac = 0.;
    nConstTrue = 0;
    if (matched) {
      ++nMatched;
      if (isTruthAna) ++nFound;
      const PseudoJet &tj = truthJets[best];
      ptTrue = tj.pt();
      etaTrue = tj.eta();
      dR = bestR;
      const auto tc = tj.constituents();
      nConstTrue = static_cast<int>(tc.size());
      leadTrue = LeadPt(tj);
      // pT fraction of the pp-jet constituents found in the reco jet
      double shared = 0., total = 0.;
      std::vector<bool> inReco(all.size(), false);
      for (const auto &c : recoJets[recoAna].constituents())
        if (!c.is_pure_ghost()) inReco[c.user_index()] = true;
      for (const auto &c : tc) {
        total += c.pt();
        if (inReco[c.user_index()]) shared += c.pt();
      }
      sharedFrac = shared / total;
    } else if (hasReco) {
      ++nFake;
    }
    tree.Fill();

    if ((i - first) % 20000 == 0)
      printf("event %lld, %lld rows, %.0f s\n", i, nRows, clock.RealTime()), clock.Continue();
  }
  tree.Write();
  out.Close();
  printf("done: %lld events with an analysis jet; reco analysis jet matched to a pp jet %lld, UE only %lld; "
         "truth analysis jets %lld, found as the reco analysis jet %lld\n", nRows, nMatched, nFake, nTruthAna, nFound);
  return 0;
}
