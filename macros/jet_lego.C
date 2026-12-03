// LEGO event displays of anti-kT R = 0.4 jets for presentations.
//
// x = eta, y = phi, z = summed particle pT per 0.1 x 0.1 cell.
//   truth panel : the hard pp event alone, clustered.
//   N20/60/100  : the same hard event plus the N soft-QCD events that sim/ml_dataset.cc
//                 embeds for it (same soft-event bookkeeping), reclustered.
// Truth jets above kJetPtMin get one colour each, ordered by pT (jet 1 = the leading jet used in
// the ML datasets). An embedded jet takes the colour of the truth jet it matches (closest jet,
// DeltaR < 0.2, as in ml_dataset.cc); its soft-event constituents are drawn in a lighter shade.
// Grey: hard-event particles outside the coloured jets. Light grey: soft-event particles outside them.
// Analysis view (*_ana_*): only the analysis jet, i.e. among jets with total pT >= 30 GeV/c and |eta| < 2 the one
// with the highest leading-particle pT (as in sim/jet_dataset.cc); khaki when it has no pp jet within DeltaR < 0.2.
// jet_lego_ev<i>_ana_note: the four analysis panels for the analysis note, drawn at their printed size with large
// legos, two short labels per panel and one legend below (generator and jet definition go into the caption).
//
// Run from the repository root with macros/run_jet_lego.sh, which sets include paths and loads
// FastJet and sim/libRootEvent.so.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <vector>

#include "TCanvas.h"
#include "TColor.h"
#include "TFile.h"
#include "TAxis.h"
#include "TH1F.h"
#include "TH2D.h"
#include "THStack.h"
#include "TLatex.h"
#include "TLegend.h"
#include "TLine.h"
#include "TMath.h"
#include "TObjArray.h"
#include "TObjString.h"
#include "TPad.h"
#include "TROOT.h"
#include "TString.h"
#include "TStyle.h"
#include "TSystem.h"
#include "TTree.h"

#include "fastjet/ClusterSequence.hh"

#include "RootEvent.h"

// Roman's style helpers (StylePad, StyleLegend) when PLOT_HELPERS is on the include path,
// otherwise minimal equivalents so the macro also runs without them.
#if __has_include("plotFuncs.h")
#include "plotFuncs.h"
#else
void StylePad(TPad *pad, Double_t LMargin, Double_t RMargin, Double_t TMargin, Double_t BMargin)
{
  pad->SetFillColor(0);
  pad->SetLeftMargin(LMargin);
  pad->SetRightMargin(RMargin);
  pad->SetTopMargin(TMargin);
  pad->SetBottomMargin(BMargin);
}
void StyleLegend(TLegend *legend, TString header = "", Double_t textSize = 0.03, Int_t textAlign = 12,
                 Double_t bordersize = 0, Double_t fillStyle = 0)
{
  legend->SetHeader(header);
  legend->SetTextAlign(textAlign);
  legend->SetBorderSize(bordersize);
  legend->SetFillStyle(fillStyle);
  legend->SetTextSize(textSize);
}
#endif

namespace jetlego {

// Physics, as in sim/ml_dataset.cc
const double kR = 0.4;
const double kLeadPtMin = 30.;  // leading hard jet pT >= 30 GeV/c ...
const double kLeadEtaMax = 2.;  // ... and |eta| < 2, otherwise no soft events are consumed
const double kMatchR = 0.2;
const int kNSoft[3] = {20, 60, 100};
const char *kSqrtS = "5.36";  // Beams:eCM in sim/pp_hard.cc and sim/pp_soft.cc; update if regenerated

// Display
const double kEtaMax = 2.5;
const int kNEta = 50;            // 0.1 in eta
const int kNPhi = 63;            // 2pi/63 ~ 0.1 in phi
const double kJetPtMin = 10.;    // truth jets above this get a colour
const double kJetEtaMax = kEtaMax - kR;
const int kMaxJets = 5;
const double kTextPx = 30.;
const double kTheta = 38., kPhiView = 32.;
const char *kJetHex[kMaxJets] = {"#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"};  // Okabe-Ito
const char *kHardHex = "#7A7A7A";
const char *kSoftHex = "#D4D4D4";

// Analysis view: only jets passing the ml_dataset.cc jet selection are coloured, in every panel.
const double kAnaPtMin = kLeadPtMin;
const double kAnaEtaMax = kLeadEtaMax;
const int kNUEShades = 4;  // jets without a pp-jet match; neighbours get different shades
const char *kUEJetHex[kNUEShades] = {"#B59B6A", "#8C7445", "#D6C49B", "#A38B5E"};

struct Track {
  double eta, phi, pt;
  bool soft;
};

struct Clustering {
  std::vector<Track> tracks;
  std::unique_ptr<fastjet::ClusterSequence> seq;
  std::vector<fastjet::PseudoJet> jets;  // sorted by pT
};

struct Layer {
  TH2D *h;
  TString label;  // empty: not in the legend
  TString sub;    // optional text line under the entry
  Layer(TH2D *hist = nullptr, TString l = "", TString s = "") : h(hist), label(l), sub(s) {}
};

struct Panel {
  TString tag;
  std::vector<TString> info;
  std::vector<Layer> layers;
  std::vector<TString> notes;  // text-only legend lines
};

struct Summary {
  Long64_t event, accepted;
  TString kind;
  int nSoft;
  double ppPt, embPt, dR, softPtInJet, ppLead, embLead;
  TString datasetCheck;
};

void AddTracks(const RootEvent *ev, bool soft, std::vector<Track> &out)
{
  for (const auto &t : ev->tracks) out.push_back({t.eta, t.phi, t.pT, soft});
}

std::unique_ptr<Clustering> Cluster(std::vector<Track> tracks)
{
  auto c = std::make_unique<Clustering>();
  c->tracks = std::move(tracks);
  std::vector<fastjet::PseudoJet> in;
  in.reserve(c->tracks.size());
  for (size_t k = 0; k < c->tracks.size(); ++k) {
    const Track &t = c->tracks[k];
    // massless, all final-state particles, as in ml_dataset.cc
    fastjet::PseudoJet p(t.pt * std::cos(t.phi), t.pt * std::sin(t.phi), t.pt * std::sinh(t.eta),
                         t.pt * std::cosh(t.eta));
    p.set_user_index(static_cast<int>(k));
    in.push_back(p);
  }
  c->seq = std::make_unique<fastjet::ClusterSequence>(in, fastjet::JetDefinition(fastjet::antikt_algorithm, kR));
  c->jets = fastjet::sorted_by_pt(c->seq->inclusive_jets());
  return c;
}

bool PassesDatasetSelection(const std::vector<fastjet::PseudoJet> &jets)
{
  return !jets.empty() && jets[0].pt() >= kLeadPtMin && std::abs(jets[0].eta()) < kLeadEtaMax;
}

// pT of the leading constituent (pt_leading in the ML datasets).
double LeadingPt(const fastjet::PseudoJet &jet)
{
  double m = 0.;
  for (const auto &k : jet.constituents()) m = std::max(m, k.pt());
  return m;
}

TString LeadingLabel(double pt) { return Form("leading particle %.1f GeV/#it{c}", pt); }

// Indices of the truth jets that get a colour.
std::vector<int> SignalJets(const std::vector<fastjet::PseudoJet> &jets)
{
  std::vector<int> sig;
  for (int j = 0; j < static_cast<int>(jets.size()) && static_cast<int>(sig.size()) < kMaxJets; ++j)
    if (jets[j].pt() > kJetPtMin && std::abs(jets[j].eta()) < kJetEtaMax) sig.push_back(j);
  return sig;
}

// Topology tag used by the automatic event choice.
TString Classify(const std::vector<fastjet::PseudoJet> &jets)
{
  const auto sig = SignalJets(jets);
  if (sig.empty() || sig[0] != 0) return "";
  // Skip events with a coloured jet split by the phi = 0 / 2pi edge of the display.
  for (int j : sig)
    if (jets[j].phi() < kR || jets[j].phi() > TMath::TwoPi() - kR) return "";
  const auto &j1 = jets[0];
  if (j1.pt() > 120. && std::abs(j1.eta()) < 1.) return "high-pT jet";
  if (sig.size() >= 3 && jets[sig[2]].pt() > 20.) {
    bool central = true;
    for (int k = 0; k < 3; ++k) central = central && std::abs(jets[sig[k]].eta()) < 1.5;
    if (central) return "three-jet";
  }
  if (sig.size() >= 2 && sig[1] == 1 && j1.pt() < 80. && jets[1].pt() > 25.) {
    const bool backToBack = std::abs(std::abs(j1.delta_phi_to(jets[1])) - TMath::Pi()) < 0.2;
    const bool central = std::abs(j1.eta()) < 1.2 && std::abs(jets[1].eta()) < 1.2;
    const bool clean = sig.size() == 2 || jets[sig[2]].pt() < 12.;
    if (backToBack && central && clean) return "dijet";
  }
  return "";
}

int Tint(const char *hex, double whiteFraction)
{
  const auto *c = gROOT->GetColor(TColor::GetColor(hex));
  auto mix = [&](float v) { return static_cast<Float_t>(v + (1. - v) * whiteFraction); };
  return TColor::GetColor(mix(c->GetRed()), mix(c->GetGreen()), mix(c->GetBlue()));
}

TH2D *NewTowers(const TString &name, int fillColor)
{
  auto *h = new TH2D(name, "", kNEta, -kEtaMax, kEtaMax, kNPhi, 0., TMath::TwoPi());
  h->SetDirectory(nullptr);
  h->SetFillColor(fillColor);
  h->SetFillStyle(1001);
  h->SetLineColor(TColor::GetColorDark(fillColor));
  h->SetLineWidth(1);
  return h;
}

void FillTower(TH2D *h, const Track &t)
{
  if (std::abs(t.eta) >= kEtaMax) return;
  h->Fill(t.eta, t.phi < 0. ? t.phi + TMath::TwoPi() : t.phi, t.pt);
}

double StackMax(const Panel &p)
{
  double m = 0.;
  for (int ix = 1; ix <= kNEta; ++ix)
    for (int iy = 1; iy <= kNPhi; ++iy) {
      double s = 0.;
      for (const auto &l : p.layers) s += l.h->GetBinContent(ix, iy);
      m = std::max(m, s);
    }
  return m;
}

std::vector<TString> CommonInfo()
{
  return {Form("PYTHIA 8, pp #sqrt{#it{s}} = %s TeV", kSqrtS), "Anti-#it{k}_{T}, #it{R} = 0.4"};
}

Panel TruthPanel(Long64_t event, const Clustering &c, const std::vector<int> &sig)
{
  Panel p;
  p.tag = Form("ev%lld_truth", event);
  p.info = CommonInfo();
  p.info.push_back(Form("Hard-QCD event %lld", event));
  p.info.push_back("No background");

  std::vector<int> owner(c.tracks.size(), -1);
  for (size_t r = 0; r < sig.size(); ++r)
    for (const auto &k : c.jets[sig[r]].constituents()) owner[k.user_index()] = static_cast<int>(r);

  auto *other = NewTowers(p.tag + "_other", TColor::GetColor(kHardHex));
  std::vector<TH2D *> jet;
  for (size_t r = 0; r < sig.size(); ++r) jet.push_back(NewTowers(Form("%s_jet%zu", p.tag.Data(), r), TColor::GetColor(kJetHex[r])));
  for (size_t k = 0; k < c.tracks.size(); ++k) FillTower(owner[k] < 0 ? other : jet[owner[k]], c.tracks[k]);

  p.layers.push_back({other, ""});
  for (size_t r = 0; r < sig.size(); ++r)
    p.layers.push_back({jet[r], Form("Jet %zu: %.1f GeV/#it{c}", r + 1, c.jets[sig[r]].pt()),
                        LeadingLabel(LeadingPt(c.jets[sig[r]]))});
  p.layers.push_back({other, "Other hard-event particles"});
  return p;
}

// Each truth jet, in pT order, takes the closest unused reco jet within kMatchR (as ml_dataset.cc
// does for the leading jet). match[r] = reco jet index or -1.
std::vector<int> MatchJets(const Clustering &truth, const std::vector<int> &sig, const Clustering &reco)
{
  std::vector<int> match(sig.size(), -1);
  std::vector<bool> used(reco.jets.size(), false);
  for (size_t r = 0; r < sig.size(); ++r) {
    double best = kMatchR;
    for (size_t j = 0; j < reco.jets.size(); ++j) {
      const double dR = truth.jets[sig[r]].delta_R(reco.jets[j]);
      if (!used[j] && dR < best) {
        best = dR;
        match[r] = static_cast<int>(j);
      }
    }
    if (match[r] >= 0) used[match[r]] = true;
  }
  return match;
}

// Legend sub-line: leading particle, with the pp value when a soft-event particle took over.
TString LeadingText(const fastjet::PseudoJet &reco, const fastjet::PseudoJet &pp)
{
  const double lead = LeadingPt(reco), leadPP = LeadingPt(pp);
  TString text = LeadingLabel(lead);
  if (std::abs(lead - leadPP) > 1e-9) text += Form(" (pp %.1f)", leadPP);
  return text;
}

Panel EmbeddedPanel(Long64_t event, int nSoft, const Clustering &truth, const std::vector<int> &sig,
                    const Clustering &emb, std::vector<int> &match)
{
  Panel p;
  p.tag = Form("ev%lld_N%d", event, nSoft);
  p.info = CommonInfo();
  p.info.push_back(Form("Hard-QCD event %lld", event));
  p.info.push_back(Form("+ %d soft-QCD events", nSoft));

  match = MatchJets(truth, sig, emb);

  std::vector<int> owner(emb.tracks.size(), -1);
  for (size_t r = 0; r < sig.size(); ++r)
    if (match[r] >= 0)
      for (const auto &k : emb.jets[match[r]].constituents()) owner[k.user_index()] = static_cast<int>(r);

  auto *ue = NewTowers(p.tag + "_ue", TColor::GetColor(kSoftHex));
  auto *other = NewTowers(p.tag + "_other", TColor::GetColor(kHardHex));
  std::vector<TH2D *> jetHard, jetSoft;
  for (size_t r = 0; r < sig.size(); ++r) {
    jetHard.push_back(NewTowers(Form("%s_jet%zu_hard", p.tag.Data(), r), TColor::GetColor(kJetHex[r])));
    jetSoft.push_back(NewTowers(Form("%s_jet%zu_soft", p.tag.Data(), r), Tint(kJetHex[r], 0.55)));
  }
  for (size_t k = 0; k < emb.tracks.size(); ++k) {
    const Track &t = emb.tracks[k];
    TH2D *h = owner[k] < 0 ? (t.soft ? ue : other) : (t.soft ? jetSoft[owner[k]] : jetHard[owner[k]]);
    FillTower(h, t);
  }

  p.layers.push_back({ue, ""});
  p.layers.push_back({other, ""});
  for (size_t r = 0; r < sig.size(); ++r) {
    p.layers.push_back({jetSoft[r], ""});
    if (match[r] >= 0)
      p.layers.push_back({jetHard[r], Form("Jet %zu: %.1f GeV/#it{c} (pp %.1f)", r + 1, emb.jets[match[r]].pt(),
                                           truth.jets[sig[r]].pt()),
                          LeadingText(emb.jets[match[r]], truth.jets[sig[r]])});
    else
      p.layers.push_back({jetHard[r], Form("Jet %zu: no match (pp %.1f)", r + 1, truth.jets[sig[r]].pt())});
  }
  if (!sig.empty()) p.layers.push_back({jetSoft[0], "Lighter shade: UE in the jet"});
  p.layers.push_back({other, "Other hard-event particles"});
  p.layers.push_back({ue, "Soft-event particles (UE)"});
  return p;
}

// Analysis jet: among jets with total pT >= kAnaPtMin and |eta| < kAnaEtaMax, the one with the highest
// leading-particle pT; -1 if none. nCand = number of jets passing the pT and eta cuts. Same definition as
// sim/jet_dataset.cc (which uses charged particles in |eta| < 0.9).
int AnalysisJet(const std::vector<fastjet::PseudoJet> &jets, int &nCand)
{
  int best = -1;
  double bestLead = -1.;
  nCand = 0;
  for (size_t j = 0; j < jets.size(); ++j) {
    if (jets[j].pt() < kAnaPtMin || std::abs(jets[j].eta()) >= kAnaEtaMax) continue;
    ++nCand;
    const double l = LeadingPt(jets[j]);
    if (l > bestLead) {
      bestLead = l;
      best = static_cast<int>(j);
    }
  }
  return best;
}

// Analysis view of one panel: only the analysis jet is coloured. It takes the colour of the pp jet it
// matches (closest coloured pp jet within kMatchR), or khaki when no pp jet above kJetPtMin is that close
// (a jet made of UE). nSoft = 0: the hard event alone (reco = truth).
Panel AnalysisPanel(Long64_t event, int nSoft, const Clustering &truth, const std::vector<int> &sig,
                    const Clustering &reco)
{
  Panel p;
  p.tag = nSoft == 0 ? Form("ev%lld_ana_truth", event) : Form("ev%lld_ana_N%d", event, nSoft);
  p.info = CommonInfo();
  p.info.push_back(Form("Hard-QCD event %lld", event));
  p.info.push_back(nSoft == 0 ? TString("No background") : TString(Form("+ %d soft-QCD events", nSoft)));
  int nCand = 0;
  const int a = AnalysisJet(reco.jets, nCand);
  p.info.push_back(Form("Jets with #it{p}_{T} > %.0f GeV/#it{c}, |#it{#eta}| < %.0f: %d", kAnaPtMin, kAnaEtaMax, nCand));
  p.info.push_back(a >= 0 ? "Shown: highest leading particle" : "No analysis jet");

  int rank = -1;
  double best = kMatchR;
  if (a >= 0)
    for (size_t r = 0; r < sig.size(); ++r) {
      const double d = truth.jets[sig[r]].delta_R(reco.jets[a]);
      if (d < best) {
        best = d;
        rank = static_cast<int>(r);
      }
    }

  std::vector<bool> inJet(reco.tracks.size(), false);
  if (a >= 0)
    for (const auto &k : reco.jets[a].constituents()) inJet[k.user_index()] = true;
  auto *ue = NewTowers(p.tag + "_ue", TColor::GetColor(kSoftHex));
  auto *other = NewTowers(p.tag + "_other", TColor::GetColor(kHardHex));
  const char *hex = rank >= 0 ? kJetHex[rank] : kUEJetHex[0];
  auto *jetHard = NewTowers(p.tag + "_jet_hard", TColor::GetColor(hex));
  auto *jetSoft = NewTowers(p.tag + "_jet_soft", rank >= 0 ? Tint(hex, 0.55) : TColor::GetColor(hex));
  for (size_t k = 0; k < reco.tracks.size(); ++k) {
    const Track &t = reco.tracks[k];
    FillTower(inJet[k] ? (t.soft ? jetSoft : jetHard) : (t.soft ? ue : other), t);
  }

  p.layers.push_back({ue});
  p.layers.push_back({other});
  p.layers.push_back({jetSoft});
  if (a >= 0) {
    const auto &j = reco.jets[a];
    if (rank >= 0) {
      p.layers.push_back({jetHard, Form("Analysis jet: %.1f GeV/#it{c}", j.pt()),
                          nSoft == 0 ? TString("") : TString(Form("pp jet %.1f GeV/#it{c}", truth.jets[sig[rank]].pt()))});
      p.layers.push_back({jetHard, "", LeadingText(j, truth.jets[sig[rank]])});
      if (nSoft > 0 && jetSoft->GetEntries() > 0) p.layers.push_back({jetSoft, "Lighter shade: UE in the jet"});
    } else {
      p.layers.push_back({jetSoft, Form("Analysis jet: %.1f GeV/#it{c}", j.pt()),
                          Form("UE only: no pp jet > %.0f at #DeltaR < %.1f", kJetPtMin, kMatchR)});
      p.layers.push_back({jetHard, "", LeadingLabel(LeadingPt(j))});
    }
  }
  p.layers.push_back({other, "Other hard-event particles"});
  if (nSoft > 0) p.layers.push_back({ue, "Soft-event particles (UE)"});
  return p;
}

void StyleLegoAxes(TH1 *frame)
{
  frame->GetXaxis()->SetTitle("#it{#eta}");
  frame->GetYaxis()->SetTitle("#it{#varphi} (rad)");
  frame->GetZaxis()->SetTitle("#it{p}_{T} (GeV/#it{c})");
  for (auto *a : {frame->GetXaxis(), frame->GetYaxis(), frame->GetZaxis()}) {
    a->SetTitleFont(43);
    a->SetLabelFont(43);
    a->SetTitleSize(kTextPx);
    a->SetLabelSize(0.85 * kTextPx);
    a->SetNdivisions(505);
    a->CenterTitle();
  }
  // phi in multiples of pi/2: exactly four divisions (no optimisation), labels replaced
  TAxis *ay = frame->GetYaxis();
  ay->SetTitle("#it{#varphi}");
  ay->SetNdivisions(204, kFALSE);
  const char *piLabels[5] = {"0", "#pi/2", "#pi", "3#pi/2", "2#pi"};
  for (int k = 0; k < 5; ++k) ay->ChangeLabel(k + 1, -1, -1, -1, -1, -1, piLabels[k]);
  frame->GetXaxis()->SetTitleOffset(2.2);
  frame->GetYaxis()->SetTitleOffset(2.2);
  frame->GetZaxis()->SetTitleOffset(1.5);
}

// Draws one panel into pad: lego on the left, context and legend on the right. compact: the lego fills the pad, with
// two short lines of text above it and no legend (the note's overview has one legend for all panels).
void DrawPanel(TPad *pad, const Panel &p, double zMax, bool compact = false)
{
  pad->cd();
  if (compact)
    StylePad(pad, 0.10, 0.03, 0.15, 0.07);
  else
    StylePad(pad, 0.11, 0.34, 0.04, 0.06);
  pad->SetTheta(kTheta);
  pad->SetPhi(kPhiView);

  // Each histogram appears once in the stack even when it is listed twice for the legend.
  auto *stack = new THStack("stack_" + p.tag, "");
  std::vector<TH2D *> added;
  for (const auto &l : p.layers) {
    if (std::find(added.begin(), added.end(), l.h) != added.end()) continue;
    added.push_back(l.h);
    if (l.h->GetEntries() > 0) stack->Add(l.h);
  }
  stack->SetMaximum(zMax);
  stack->Draw("lego1 0");  // "0": empty cells are not drawn
  pad->Update();
  StyleLegoAxes(stack->GetHistogram());

  if (compact) {
    TString bkg, jet;
    for (const auto &line : p.info)
      if (line.BeginsWith("No background") || line.BeginsWith("+ ")) bkg = line;
    for (const auto &l : p.layers)
      if (l.label.BeginsWith("Analysis jet")) {
        jet = l.label;
        if (!l.sub.IsNull()) jet += " (" + l.sub + ")";
      }
    TString ev = "Hard event";
    for (const auto &line : p.info)
      if (line.BeginsWith("Hard-QCD event ")) ev = "Hard event " + line(15, line.Length());
    bkg = bkg.BeginsWith("+ ") ? ev + " + " + bkg(2, bkg.Length()) : ev + ", no background";
    auto *t = new TLatex();
    t->SetNDC();
    t->SetTextFont(43);
    t->SetTextSize(kTextPx);
    t->SetTextAlign(13);
    t->DrawLatex(0.03, 0.975, bkg);
    t->SetTextColor(kGray + 2);
    t->DrawLatex(0.03, 0.975 - 1.3 * kTextPx / pad->GetWh() / pad->GetHNDC(), jet.IsNull() ? "No analysis jet" : jet);
    pad->Modified();
    pad->Update();
    return;
  }

  const double x1 = 0.665, x2 = 0.995, dy = 1.45 * kTextPx / pad->GetWh() / pad->GetHNDC();
  double y = 0.96;
  auto *info = new TLegend(x1, y - dy * p.info.size(), x2, y);
  info->SetTextFont(43);
  StyleLegend(info, "", kTextPx);
  info->SetMargin(0.03);
  for (const auto &line : p.info) info->AddEntry(static_cast<TObject *>(nullptr), line, "");
  info->Draw();
  y -= dy * (p.info.size() + 0.6);

  int nEntries = 0;
  for (const auto &l : p.layers) nEntries += !l.label.IsNull() + !l.sub.IsNull();
  auto *legend = new TLegend(x1, y - dy * nEntries, x2, y);
  legend->SetTextFont(43);
  StyleLegend(legend, "", kTextPx);
  legend->SetMargin(0.12);
  for (const auto &l : p.layers) {
    if (!l.label.IsNull()) legend->AddEntry(l.h, l.label, "f");
    if (!l.sub.IsNull()) legend->AddEntry(static_cast<TObject *>(nullptr), "#color[" + TString::Itoa(kGray + 2, 10) + "]{" + l.sub + "}", "");
  }
  legend->Draw();

  pad->Modified();
  pad->Update();
}

void Save(TCanvas &c, const TString &outDir, const TString &name)
{
  for (const char *ext : {"pdf", "png"}) c.SaveAs(Form("%s/%s.%s", outDir.Data(), name.Data(), ext));
}

// Finds ppTruth of this event in ml_dataset<N>.root and compares PbPbtruth and pt_leading with the display.
TString CheckDataset(const TString &pattern, int nSoft, Long64_t accepted, double ppPt, double embPt, double ppLead)
{
  if (pattern.IsNull()) return "";
  const TString path = Form(pattern.Data(), nSoft);
  if (gSystem->AccessPathName(path)) return "dataset not found";
  std::unique_ptr<TFile> f(TFile::Open(path));
  TTree *t = nullptr;
  if (f) f->GetObject("t", t);
  if (!t) return "no tree t";
  double ppTruth = 0., pbpbTruth = 0., ptLeading = 0.;
  t->SetBranchStatus("*", false);
  t->SetBranchStatus("ppTruth", true);
  t->SetBranchStatus("PbPbtruth", true);
  t->SetBranchStatus("pt_leading", true);
  t->SetBranchAddress("ppTruth", &ppTruth);
  t->SetBranchAddress("PbPbtruth", &pbpbTruth);
  t->SetBranchAddress("pt_leading", &ptLeading);
  // Entry index = accepted index minus the earlier events that failed the DeltaR < 0.2 match.
  for (Long64_t e = std::min(accepted, t->GetEntries() - 1); e >= std::max<Long64_t>(0, accepted - 2000); --e) {
    t->GetEntry(e);
    if (std::abs(ppTruth - ppPt) < 1e-9 * ppPt) {
      const bool same = std::abs(pbpbTruth - embPt) < 1e-9 * pbpbTruth && std::abs(ptLeading - ppLead) < 1e-9 * ppLead;
      return Form("entry %lld, PbPbtruth %.4f, pt_leading %.4f %s", e, pbpbTruth, ptLeading,
                  same ? "(identical)" : "(DIFFERENT)");
    }
  }
  return "ppTruth not found near the expected entry";
}

}  // namespace jetlego

// hardPath, softPath : Pythia trees (tree "t", branch "events")
// outDir             : output folder for PDF and PNG files and jet_lego_summary.txt
// events             : "auto" (first dijet, three-jet and high-pT event) or hard-event indices "12,345"
// datasetPattern     : e.g. "pp_simulations/ml_dataset%d.root" to cross-check against the ML datasets
// maxScan            : last hard event looked at in "auto" mode
void jet_lego(const char *hardPath, const char *softPath, const char *outDir = "output/jet_lego",
              const char *events = "auto", const char *datasetPattern = "", Long64_t maxScan = 20000)
{
  using namespace jetlego;
  gStyle->SetOptStat(0);
  gStyle->SetOptTitle(0);
  gStyle->SetImageScaling(2.);
  gSystem->mkdir(outDir, kTRUE);

  std::unique_ptr<TFile> hardFile(TFile::Open(hardPath));
  std::unique_ptr<TFile> softFile(TFile::Open(softPath));
  if (!hardFile || hardFile->IsZombie() || !softFile || softFile->IsZombie()) {
    printf("jet_lego: cannot open %s or %s\n", hardPath, softPath);
    return;
  }
  TTree *hardTree = nullptr, *softTree = nullptr;
  hardFile->GetObject("t", hardTree);
  softFile->GetObject("t", softTree);
  if (!hardTree || !softTree) {
    printf("jet_lego: tree t missing\n");
    return;
  }
  RootEvent *hardEvent = nullptr, *softEvent = nullptr;
  hardTree->SetBranchAddress("events", &hardEvent);
  softTree->SetBranchAddress("events", &softEvent);
  const Long64_t nSoftEntries = softTree->GetEntries();

  // Requested events, or topologies to look for.
  const bool autoMode = TString(events) == "auto";
  std::vector<Long64_t> wanted;
  if (!autoMode) {
    std::unique_ptr<TObjArray> tok(TString(events).Tokenize(","));
    for (auto *o : *tok) wanted.push_back(static_cast<TObjString *>(o)->GetString().Atoll());
  }
  std::vector<TString> kinds = {"dijet", "three-jet", "high-pT jet"};

  // Scan from event 0: the soft events of hard event i start at (accepted index) * N, where the
  // accepted index counts earlier hard events passing the ml_dataset.cc selection.
  struct Pick {
    Long64_t event, accepted;
    TString kind;
  };
  std::vector<Pick> picks;
  const Long64_t last = autoMode ? std::min(maxScan, hardTree->GetEntries() - 1)
                                 : *std::max_element(wanted.begin(), wanted.end());
  Long64_t accepted = 0;
  for (Long64_t i = 0; i <= last; ++i) {
    hardTree->GetEntry(i);
    std::vector<Track> tracks;
    AddTracks(hardEvent, false, tracks);
    auto c = Cluster(std::move(tracks));
    const bool pass = PassesDatasetSelection(c->jets);
    if (pass) {
      if (autoMode) {
        const TString kind = Classify(c->jets);
        auto it = std::find(kinds.begin(), kinds.end(), kind);
        if (!kind.IsNull() && it != kinds.end()) {
          picks.push_back({i, accepted, kind});
          kinds.erase(it);
        }
      } else if (std::find(wanted.begin(), wanted.end(), i) != wanted.end()) {
        picks.push_back({i, accepted, "requested"});
      }
      ++accepted;
    } else if (!autoMode && std::find(wanted.begin(), wanted.end(), i) != wanted.end()) {
      printf("jet_lego: event %lld fails the dataset selection (leading jet pT >= 30, |eta| < 2), skipped\n", i);
    }
    if (autoMode && kinds.empty()) break;
  }
  if (autoMode && !kinds.empty())
    for (const auto &k : kinds) printf("jet_lego: no %s event found up to event %lld\n", k.Data(), last);

  std::vector<Summary> summary;
  for (const auto &pick : picks) {
    hardTree->GetEntry(pick.event);
    std::vector<Track> hardTracks;
    AddTracks(hardEvent, false, hardTracks);
    auto truth = Cluster(hardTracks);
    const auto sig = SignalJets(truth->jets);

    std::vector<Panel> panels, anaPanels;
    panels.push_back(TruthPanel(pick.event, *truth, sig));
    anaPanels.push_back(AnalysisPanel(pick.event, 0, *truth, sig, *truth));
    std::vector<std::unique_ptr<Clustering>> keep;  // jets referenced by panels stay valid
    for (int nSoft : kNSoft) {
      std::vector<Track> tracks = hardTracks;
      for (int j = 0; j < nSoft; ++j) {
        softTree->GetEntry((pick.accepted * nSoft + j) % nSoftEntries);
        AddTracks(softEvent, true, tracks);
      }
      auto emb = Cluster(std::move(tracks));
      std::vector<int> match;
      panels.push_back(EmbeddedPanel(pick.event, nSoft, *truth, sig, *emb, match));
      anaPanels.push_back(AnalysisPanel(pick.event, nSoft, *truth, sig, *emb));

      Summary s{pick.event, pick.accepted, pick.kind, nSoft, truth->jets[0].pt(), -1., -1., 0.,
                LeadingPt(truth->jets[0]), -1., ""};
      if (match[0] >= 0) {
        const auto &j = emb->jets[match[0]];
        s.embPt = j.pt();
        s.dR = truth->jets[0].delta_R(j);
        s.embLead = LeadingPt(j);
        for (const auto &k : j.constituents())
          if (emb->tracks[k.user_index()].soft) s.softPtInJet += k.pt();
        s.datasetCheck = CheckDataset(datasetPattern, nSoft, pick.accepted, s.ppPt, s.embPt, s.ppLead);
      } else {
        s.datasetCheck = "leading jet not matched (event absent from the dataset)";
      }
      summary.push_back(s);
      keep.push_back(std::move(emb));
    }

    double zMax = 0.;
    for (const auto &p : panels) zMax = std::max(zMax, StackMax(p));
    zMax *= 1.08;

    // Same data in both views, so one z range for all eight panels of the event.
    for (const auto *set : {&panels, &anaPanels}) {
      for (const auto &p : *set) {
        TCanvas c("c_" + p.tag, "", 1400, 1000);
        DrawPanel(&c, p, zMax);
        Save(c, outDir, "jet_lego_" + p.tag);
      }
      const TString name = Form("jet_lego_ev%lld_%soverview", pick.event, set == &panels ? "" : "ana_");
      TCanvas all("c_" + name, "", 2800, 2000);
      all.Divide(2, 2, 0.001, 0.001);
      for (size_t k = 0; k < set->size(); ++k) DrawPanel(static_cast<TPad *>(all.cd(k + 1)), (*set)[k], zMax);
      Save(all, outDir, name);
    }

    // Overview for the analysis note: drawn at its printed size (text of kTextPx is about 8 pt when the canvas is
    // printed 16.5 cm wide), the four legos large, one legend below them. The common context (generator, jet
    // definition, selection) goes into the caption.
    {
      const TString name = Form("jet_lego_ev%lld_ana_note", pick.event);
      TCanvas note("c_" + name, "", 1760, 1480);
      auto *grid = new TPad("grid_" + name, "", 0, 0.06, 1, 1);
      auto *strip = new TPad("strip_" + name, "", 0, 0, 1, 0.06);
      grid->SetFillColor(0);
      strip->SetFillColor(0);
      grid->Draw();
      strip->Draw();
      grid->Divide(2, 2, 0.001, 0.001);
      for (size_t k = 0; k < anaPanels.size() && k < 4; ++k)
        DrawPanel(static_cast<TPad *>(grid->cd(k + 1)), anaPanels[k], zMax, true);
      strip->cd();
      auto *legend = new TLegend(0.01, 0.0, 0.99, 1.0);
      legend->SetTextFont(43);
      StyleLegend(legend, "", kTextPx);
      legend->SetNColumns(4);
      legend->SetMargin(0.12);
      const std::vector<std::pair<const char *, const char *>> entries = {
          {"_jet_hard", "Analysis jet: hard event"}, {"_jet_soft", "Analysis jet: soft events"},
          {"_other", "Other hard-event particles"}, {"_ue", "Soft-event particles (UE)"}};
      for (const auto &[suffix, lab] : entries)
        for (const auto &l : anaPanels.back().layers)
          if (TString(l.h->GetName()).EndsWith(suffix)) {
            legend->AddEntry(l.h, lab, "f");
            break;
          }
      legend->Draw();
      Save(note, outDir, name);
    }
  }

  std::ofstream txt(Form("%s/jet_lego_summary.txt", outDir));
  const TString header =
      "event  accepted  kind         N    pp jet pT  embedded pT  dR      soft pT in jet  pp lead  emb lead  dataset check";
  printf("\n%s\n", header.Data());
  txt << header << "\n";
  for (const auto &s : summary) {
    const TString line = Form("%-6lld %-9lld %-12s %-4d %-10.2f %-12.2f %-7.4f %-15.2f %-8.2f %-9.2f %s", s.event,
                              s.accepted, s.kind.Data(), s.nSoft, s.ppPt, s.embPt, s.dR, s.softPtInJet, s.ppLead,
                              s.embLead, s.datasetCheck.Data());
    printf("%s\n", line.Data());
    txt << line << "\n";
  }
}
