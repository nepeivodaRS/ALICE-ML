// Response dataset for an ML surrogate of embedding: pp jet -> jet in the simplified Pb-Pb event.
//
// The surrogate learns P(pT_PbPb | pT_pp, pp-jet features, background-event features), from which response
// matrices are built without embedding. For every hard event:
//   1. particles: charged, |eta| < 0.9, pT > 0.15 GeV/c (ALICE tracks)
//   2. pp jets: anti-kT R = 0.4 on the hard event alone, pT > 5 GeV/c, |eta| < 0.5. Events without one are skipped.
//   3. embedding: N soft events drawn at random from a soft-event pool that depends on the split
//      (train / validation / test pools are disjoint). Same random numbers as sim/jet_dataset.cc.
//   4. embedded (reco) jets: anti-kT R = 0.4 with active area on hard + soft particles;
//      rho = median pT/A of kT R = 0.2 jets (two hardest removed); pT_sub = pT_raw - rho * A.
//   5. every pp jet is matched to the closest embedded jet within DeltaR < 0.2 (embedded jets at any eta, so a
//      jet axis that moves across the |eta| = 0.5 edge is not counted as a miss; eta is stored).
// Output tree "jets": one entry per pp jet.
//   pp jet (condition):        pt_pp, eta_pp, phi_pp, n_const_pp, lead_pp[5], z_lead_pp, girth_pp, ptd_pp, mass_pp,
//                              rank_pp, constituents c_pt, c_deta, c_dphi
//   background event (condition, known before embedding: the host event alone):
//                              n_soft, mult_bkg, sumpt_bkg, rho_bkg, sigma_bkg, dpt_rc (one random cone)
//   embedded jet (target):     matched, mutual, pt_raw, area, rho, pt_sub, eta, phi, n_const, lead, girth, ptd, dr,
//                              shared_frac, soft_pt_in_jet, is_analysis_jet
//
// Usage: response_dataset hard.root soft.root out.root N firstHard lastHard [seed]
//   N > 0: fixed number of soft events; N < 0: uniform in [1, |N|] per event (mixed background)
//   split by hard-event index: i % 20 < 14 train, < 17 validation, else test

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include <TFile.h>
#include <TMath.h>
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
const double kEtaMax = 0.9, kPtMin = 0.15;  // particles
const double kJetEtaMax = kEtaMax - kR;      // jets
const double kPPPtMin = 5.;                  // pp jets kept
const double kAnaPtMin = 30.;                // analysis jet: highest leading pT among jets with pT_raw >= 30
const int kNLead = 5;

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

bool Accept(const RootTrack &t) { return IsCharged(t.pid) && std::abs(t.eta) < kEtaMax && t.pT > kPtMin; }

PseudoJet Make(double pt, double eta, double phi, int index)
{
  PseudoJet p(pt * std::cos(phi), pt * std::sin(phi), pt * std::sinh(eta), pt * std::cosh(eta));
  p.set_user_index(index);
  return p;
}

std::vector<PseudoJet> RealConstituents(const PseudoJet &j)
{
  std::vector<PseudoJet> cons;
  const bool ghosts = j.has_area();  // is_pure_ghost() throws for jets without area
  for (const auto &c : j.constituents())
    if (!ghosts || !c.is_pure_ghost()) cons.push_back(c);
  return sorted_by_pt(cons);
}

struct Shape {
  int n = 0;
  double lead = 0., girth = 0., ptd = 0.;
};

Shape JetShape(const PseudoJet &j, const std::vector<PseudoJet> &cons)
{
  Shape s;
  s.n = static_cast<int>(cons.size());
  double sumPt = 0., sumPt2 = 0., sumPtR = 0.;
  for (const auto &c : cons) {
    sumPt += c.pt();
    sumPt2 += c.pt() * c.pt();
    sumPtR += c.pt() * c.delta_R(j);
  }
  s.lead = s.n ? cons[0].pt() : 0.;
  s.girth = sumPt > 0 ? sumPtR / sumPt : 0.;
  s.ptd = sumPt > 0 ? std::sqrt(sumPt2) / sumPt : 0.;
  return s;
}

int AnalysisJet(const std::vector<PseudoJet> &jets)
{
  int best = -1;
  double bestLead = -1.;
  for (size_t j = 0; j < jets.size(); ++j) {
    if (jets[j].pt() < kAnaPtMin) continue;
    const auto cons = RealConstituents(jets[j]);
    const double l = cons.empty() ? 0. : cons[0].pt();
    if (l > bestLead) {
      bestLead = l;
      best = static_cast<int>(j);
    }
  }
  return best;
}

struct SoftPool {
  std::vector<Long64_t> offset{0};
  std::vector<float> pt, eta, phi;
  Long64_t size() const { return static_cast<Long64_t>(offset.size()) - 1; }
};

SoftPool LoadSoft(TTree *tree)
{
  SoftPool pool;
  RootEvent *ev = nullptr;
  tree->SetBranchAddress("events", &ev);
  const Long64_t n = tree->GetEntries();
  for (Long64_t i = 0; i < n; ++i) {
    tree->GetEntry(i);
    for (const auto &t : ev->tracks)
      if (Accept(t)) {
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
    fprintf(stderr, "usage: %s hard.root soft.root out.root N firstHard lastHard [seed]\n", argv[0]);
    return 1;
  }
  const int nArg = std::atoi(argv[4]);
  const Long64_t first = std::atoll(argv[5]), last = std::atoll(argv[6]);
  const unsigned long seed = argc > 7 ? std::strtoul(argv[7], nullptr, 10) : 12345;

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
  const SoftPool soft = LoadSoft(softTree);
  printf("soft pool: %lld events, %zu particles, loaded in %.0f s\n", soft.size(), soft.pt.size(), clock.RealTime());
  clock.Continue();
  const Long64_t poolEdge[4] = {0, soft.size() * 70 / 100, soft.size() * 85 / 100, soft.size()};

  RootEvent *hard = nullptr;
  hardTree->SetBranchAddress("events", &hard);

  TFile out(argv[3], "RECREATE");
  TTree tree("jets", "one entry per pp jet: pp jet, background event, matched embedded jet");
  Long64_t event;
  Int_t split, nSoft, multBkg, nPP, rankPP, nConstPP, isTruthAna, matched, mutual, nConst, isAnalysisJet;
  Float_t ptPP, etaPP, phiPP, leadPP[kNLead], zLeadPP, girthPP, ptdPP, massPP;
  Float_t sumptBkg, rhoBkg, sigmaBkg, dptRC;
  Float_t ptRaw, area, rho, ptSub, eta, phi, lead, girth, ptd, dR, sharedFrac, softPtInJet;
  std::vector<float> cPt, cEta, cPhi;
  tree.Branch("event", &event);
  tree.Branch("split", &split, "split/I");
  // pp jet
  tree.Branch("n_pp", &nPP, "n_pp/I");
  tree.Branch("rank_pp", &rankPP, "rank_pp/I");
  tree.Branch("pt_pp", &ptPP, "pt_pp/F");
  tree.Branch("eta_pp", &etaPP, "eta_pp/F");
  tree.Branch("phi_pp", &phiPP, "phi_pp/F");
  tree.Branch("n_const_pp", &nConstPP, "n_const_pp/I");
  tree.Branch("lead_pp", leadPP, Form("lead_pp[%d]/F", kNLead));
  tree.Branch("z_lead_pp", &zLeadPP, "z_lead_pp/F");
  tree.Branch("girth_pp", &girthPP, "girth_pp/F");
  tree.Branch("ptd_pp", &ptdPP, "ptd_pp/F");
  tree.Branch("mass_pp", &massPP, "mass_pp/F");
  tree.Branch("is_truth_ana", &isTruthAna, "is_truth_ana/I");
  tree.Branch("c_pt", &cPt);
  tree.Branch("c_deta", &cEta);
  tree.Branch("c_dphi", &cPhi);
  // background (host) event: the soft events alone
  tree.Branch("n_soft", &nSoft, "n_soft/I");
  tree.Branch("mult_bkg", &multBkg, "mult_bkg/I");
  tree.Branch("sumpt_bkg", &sumptBkg, "sumpt_bkg/F");
  tree.Branch("rho_bkg", &rhoBkg, "rho_bkg/F");
  tree.Branch("sigma_bkg", &sigmaBkg, "sigma_bkg/F");
  tree.Branch("dpt_rc", &dptRC, "dpt_rc/F");
  // embedded jet
  tree.Branch("matched", &matched, "matched/I");
  tree.Branch("mutual", &mutual, "mutual/I");
  tree.Branch("rho", &rho, "rho/F");
  tree.Branch("pt_raw", &ptRaw, "pt_raw/F");
  tree.Branch("area", &area, "area/F");
  tree.Branch("pt_sub", &ptSub, "pt_sub/F");
  tree.Branch("eta", &eta, "eta/F");
  tree.Branch("phi", &phi, "phi/F");
  tree.Branch("n_const", &nConst, "n_const/I");
  tree.Branch("lead", &lead, "lead/F");
  tree.Branch("girth", &girth, "girth/F");
  tree.Branch("ptd", &ptd, "ptd/F");
  tree.Branch("dr", &dR, "dr/F");
  tree.Branch("shared_frac", &sharedFrac, "shared_frac/F");
  tree.Branch("soft_pt_in_jet", &softPtInJet, "soft_pt_in_jet/F");
  tree.Branch("is_analysis_jet", &isAnalysisJet, "is_analysis_jet/I");

  const JetDefinition antikt(antikt_algorithm, kR), kt(kt_algorithm, 0.2);
  const GhostedAreaSpec ghosts(kEtaMax, 1, 0.005);
  const AreaDefinition areaDef(active_area_explicit_ghosts, ghosts);
  const Selector rhoRange = SelectorAbsRapMax(kEtaMax - 0.2) * (!SelectorNHardest(2));
  const Selector jetRange = SelectorAbsEtaMax(kJetEtaMax);

  Long64_t nEvents = 0, nRows = 0, nMatched = 0;
  const Long64_t lastHard = std::min(last, hardTree->GetEntries());
  for (Long64_t i = first; i < lastHard; ++i) {
    hardTree->GetEntry(i);
    event = i;
    const int s = static_cast<int>(i % 20);
    split = s < 14 ? 0 : (s < 17 ? 1 : 2);

    std::vector<PseudoJet> hardParts;
    for (const auto &t : hard->tracks)
      if (Accept(t)) hardParts.push_back(Make(t.pT, t.eta, t.phi, static_cast<int>(hardParts.size())));
    ClusterSequence ppSeq(hardParts, antikt);
    const auto ppJets = sorted_by_pt((SelectorPtMin(kPPPtMin) * jetRange)(ppSeq.inclusive_jets()));
    if (ppJets.empty()) continue;
    ++nEvents;
    const int truthAna = AnalysisJet(ppJets);

    // embedding: identical random numbers to sim/jet_dataset.cc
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
    sumptBkg = 0.;
    for (Long64_t k : drawn)
      for (Long64_t p = soft.offset[k]; p < soft.offset[k + 1]; ++p) {
        all.push_back(Make(soft.pt[p], soft.eta[p], soft.phi[p], static_cast<int>(all.size())));
        softOnly.push_back(all.back());
        sumptBkg += soft.pt[p];
      }
    multBkg = static_cast<int>(softOnly.size());

    // background event alone: rho, its spread, one random cone (what embedding into a real event would know)
    JetMedianBackgroundEstimator bgeSoft(rhoRange, kt, areaDef);
    bgeSoft.set_particles(softOnly);
    rhoBkg = bgeSoft.rho();
    sigmaBkg = bgeSoft.sigma();
    const double rcEta = std::uniform_real_distribution<double>(-kJetEtaMax, kJetEtaMax)(rng);
    const double rcPhi = std::uniform_real_distribution<double>(0., TMath::TwoPi())(rng);
    const PseudoJet rcAxis = Make(1., rcEta, rcPhi, -1);
    double rcPt = 0.;
    for (const auto &p : softOnly)
      if (p.delta_R(rcAxis) < kR) rcPt += p.pt();
    dptRC = rcPt - rhoBkg * TMath::Pi() * kR * kR;

    // embedded event
    ClusterSequenceArea recoSeq(all, antikt, areaDef);
    const auto recoJets = sorted_by_pt(recoSeq.inclusive_jets(1.));
    const auto recoAcc = jetRange(recoJets);
    JetMedianBackgroundEstimator bge(rhoRange, kt, areaDef);
    bge.set_particles(all);
    rho = bge.rho();
    const int recoAna = AnalysisJet(recoAcc);  // the jet the analysis would select in this event
    const int anaHist = recoAna >= 0 ? recoAcc[recoAna].cluster_hist_index() : -1;

    // closest pp jet of every embedded jet, for the mutual-match flag
    std::vector<int> closestPP(recoJets.size(), -1);
    for (size_t r = 0; r < recoJets.size(); ++r) {
      double best = kMatchR;
      for (size_t p = 0; p < ppJets.size(); ++p) {
        const double d = ppJets[p].delta_R(recoJets[r]);
        if (d < best) best = d, closestPP[r] = static_cast<int>(p);
      }
    }

    nPP = static_cast<int>(ppJets.size());
    for (size_t p = 0; p < ppJets.size(); ++p) {
      const PseudoJet &pj = ppJets[p];
      const auto pc = RealConstituents(pj);
      const Shape ps = JetShape(pj, pc);
      rankPP = static_cast<int>(p);
      ptPP = pj.pt();
      etaPP = pj.eta();
      phiPP = pj.phi();
      nConstPP = ps.n;
      for (int k = 0; k < kNLead; ++k) leadPP[k] = k < ps.n ? pc[k].pt() : 0.f;
      zLeadPP = ps.lead / ptPP;
      girthPP = ps.girth;
      ptdPP = ps.ptd;
      massPP = pj.m2() > 0 ? pj.m() : 0.;
      isTruthAna = static_cast<int>(p) == truthAna;
      cPt.clear(); cEta.clear(); cPhi.clear();
      for (const auto &c : pc) {
        cPt.push_back(c.pt());
        cEta.push_back(c.eta() - pj.eta());
        cPhi.push_back(pj.delta_phi_to(c));
      }

      int best = -1;
      double bestR = kMatchR;
      for (size_t r = 0; r < recoJets.size(); ++r) {
        const double d = pj.delta_R(recoJets[r]);
        if (d < bestR) bestR = d, best = static_cast<int>(r);
      }
      matched = best >= 0;
      mutual = matched && closestPP[best] == static_cast<int>(p);
      isAnalysisJet = matched && recoJets[best].cluster_hist_index() == anaHist;
      ptRaw = area = ptSub = eta = phi = lead = girth = ptd = dR = sharedFrac = softPtInJet = 0.;
      nConst = 0;
      if (matched) {
        ++nMatched;
        const PseudoJet &rj = recoJets[best];
        const auto rc = RealConstituents(rj);
        const Shape rs = JetShape(rj, rc);
        ptRaw = rj.pt();
        area = rj.area();
        ptSub = ptRaw - rho * area;
        eta = rj.eta();
        phi = rj.phi();
        nConst = rs.n;
        lead = rs.lead;
        girth = rs.girth;
        ptd = rs.ptd;
        dR = bestR;
        std::vector<char> inReco(all.size(), 0);
        for (const auto &c : rc) {
          inReco[c.user_index()] = 1;
          if (c.user_index() >= nHard) softPtInJet += c.pt();
        }
        double shared = 0.;
        for (const auto &c : pc)
          if (inReco[c.user_index()]) shared += c.pt();
        sharedFrac = shared / ptPP;
      }
      tree.Fill();
      ++nRows;
    }

    if ((i - first) % 20000 == 0)
      printf("event %lld, %lld pp jets, %.0f s\n", i, nRows, clock.RealTime()), clock.Continue();
  }
  tree.Write();
  out.Close();
  printf("done: %lld events with a pp jet, %lld pp jets, %lld matched to an embedded jet\n", nEvents, nRows, nMatched);
  return 0;
}
