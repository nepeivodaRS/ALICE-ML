#include <TDatabasePDG.h>
#include <TParticlePDG.h>
#include <iostream>
#include <cmath>
#include <TFile.h>
#include <TTree.h>
#include <TH1D.h>
#include <TCanvas.h>
#include <TPad.h>
#include <TStyle.h>
#include <TColor.h>
#include <TMath.h>
#include <TString.h>

#include "RootEvent.h"

using namespace std;

// Usage (ROOT prompt):
//   gSystem->Load("libRootEvent.so");
//   .L macros/data_quality.cc
//   data_quality("path/pp_hard.root", "path/pp_soft.root", "output_dir");
void data_quality(const char *hardPath = "pp_hard.root",
                  const char *softPath = "pp_soft.root",
                  const char *outDir   = ".")
{
    
    gStyle->SetOptStat(0);

    // Scientific font
    gStyle->SetLabelFont(42, "XYZ");
    gStyle->SetTitleFont(42, "XYZ");

    gStyle->SetLabelSize(0.045, "XYZ");
    gStyle->SetTitleSize(0.050, "XYZ");

    gStyle->SetTitleOffset(1.15, "X");
    gStyle->SetTitleOffset(1.25, "Y");

    // Frame and line settings
    gStyle->SetFrameLineWidth(2);
    gStyle->SetHistLineWidth(2);

    // Ticks on all four sides
    gStyle->SetPadTickX(1);
    gStyle->SetPadTickY(1);

    // White background
    gStyle->SetCanvasColor(0);
    gStyle->SetPadColor(0);
    gStyle->SetFrameFillColor(0);

    
    TFile *hardFile = TFile::Open(hardPath, "READ");
    TFile *softFile = TFile::Open(softPath, "READ");

    if (!hardFile || hardFile->IsZombie() ||
        !softFile || softFile->IsZombie()) {

        cerr << "Error: Could not open particle ROOT files."
             << endl;
        return;
    }

    
    TTree *hardTree = nullptr;
    TTree *softTree = nullptr;

    hardFile->GetObject("t", hardTree);
    softFile->GetObject("t", softTree);

    if (!hardTree || !softTree) {
        cerr << "Error: Could not find tree 't'." << endl;
        return;
    }

    
    RootEvent *hardEvent = nullptr;
    RootEvent *softEvent = nullptr;

    hardTree->SetBranchAddress("events", &hardEvent);
    softTree->SetBranchAddress("events", &softEvent);

    
    // Transverse momentum

    TH1D *hHardPt = new TH1D(
        "hHardPt",
        "Hard pp;p_{T} [GeV];(1/N_{events}) dN_{tracks}/dp_{T} [GeV^{-1}]",
        100, 0, 100
    );

    TH1D *hSoftPt = new TH1D(
        "hSoftPt",
        "Soft pp;p_{T} [GeV];(1/N_{events}) dN_{tracks}/dp_{T} [GeV^{-1}]",
        100, 0, 10
    );

    // Pseudorapidity

    TH1D *hHardEta = new TH1D(
        "hHardEta",
        "Hard pp;#eta;(1/N_{events}) dN_{tracks}/d#eta",
        100, -5, 5
    );

    TH1D *hSoftEta = new TH1D(
        "hSoftEta",
        "Soft pp;#eta;(1/N_{events}) dN_{tracks}/d#eta",
        100, -5, 5
    );

    // Azimuthal angle

    TH1D *hHardPhi = new TH1D(
        "hHardPhi",
        "Hard pp;#phi [rad];(1/N_{events}) dN_{tracks}/d#phi [rad^{-1}]",
        64, -TMath::Pi(), TMath::Pi()
    );

    TH1D *hSoftPhi = new TH1D(
        "hSoftPhi",
        "Soft pp;#phi [rad];(1/N_{events}) dN_{tracks}/d#phi [rad^{-1}]",
        64, -TMath::Pi(), TMath::Pi()
    );

    // Particle multiplicity per event

    TH1D *hHardN = new TH1D(
        "hHardN",
        "Hard pp;Particles per event;(1/N_{events}) dN_{events}/dn",
        200, 0, 2000
    );

    TH1D *hSoftN = new TH1D(
        "hSoftN",
        "Soft pp;Particles per event;(1/N_{events}) dN_{events}/dn",
        200, 0, 2000
    );

    // --------------------------------------------------
    // 6. Fill histograms
    // --------------------------------------------------

    auto fillHistograms = [](
        TTree *tree,
        RootEvent *&event,
        TH1D *hPt,
        TH1D *hEta,
        TH1D *hPhi,
        TH1D *hN
    ) -> Long64_t {

        Long64_t nEntries = tree->GetEntries();
        Long64_t nProcessed = 0;

        for (Long64_t i = 0; i < nEntries; ++i) {

            tree->GetEntry(i);

            if (event == nullptr)
                continue;

            ++nProcessed;

            int nParticles = 0;

            for (const auto &track : event->tracks) {

                // Skip invalid values

                if (!std::isfinite(track.pT) ||
                    !std::isfinite(track.eta) ||
                    !std::isfinite(track.phi)) {
                    continue;
                }
                // Identify charged particles
                TParticlePDG *particle =
                    TDatabasePDG::Instance()->GetParticle(track.pid);

                if (particle == nullptr)
                    continue;

                if (particle->Charge() == 0)
                    continue;

   
                // Fill particle distributions

                hPt->Fill(track.pT);
                hEta->Fill(track.eta);
                hPhi->Fill(track.phi);

                ++nParticles;
            }

            // One multiplicity entry per event

            hN->Fill(nParticles);
        }

        return nProcessed;
    };

    Long64_t nHardEvents = fillHistograms(
        hardTree, hardEvent,
        hHardPt, hHardEta, hHardPhi, hHardN
    );

    Long64_t nSoftEvents = fillHistograms(
        softTree, softEvent,
        hSoftPt, hSoftEta, hSoftPhi, hSoftN
    );

    
    // Particle distributions:
    // (1/N_events) * dN_tracks/d(variable)

    auto normalizePerEvent = [](TH1D *h, double nEvents) {

        if (nEvents > 0) {

            h->Scale(1.0 / nEvents, "width");

        } else {

            cout << "Warning: No events for "
                 << h->GetName() << endl;
        }
    };

    // Hard pp

    normalizePerEvent(hHardPt, nHardEvents);
    normalizePerEvent(hHardEta, nHardEvents);
    normalizePerEvent(hHardPhi, nHardEvents);

    // Soft QCD

    normalizePerEvent(hSoftPt, nSoftEvents);
    normalizePerEvent(hSoftEta, nSoftEvents);
    normalizePerEvent(hSoftPhi, nSoftEvents);

    // Multiplicity distributions:
    // (1/N_events) * dN_events/dn

    normalizePerEvent(hHardN, nHardEvents);
    normalizePerEvent(hSoftN, nSoftEvents);

    
    cout << "\n========== EVENT INFORMATION ==========" << endl;

    cout << "Hard pp events: " << nHardEvents << endl;
    cout << "Soft QCD events: " << nSoftEvents << endl;

    cout << "\n========== NORMALIZATION CHECK ==========" << endl;

    cout << "Hard pT integral: "
         << hHardPt->Integral("width") << endl;

    cout << "Soft pT integral: "
         << hSoftPt->Integral("width") << endl;

    cout << "Hard eta integral: "
         << hHardEta->Integral("width") << endl;

    cout << "Soft eta integral: "
         << hSoftEta->Integral("width") << endl;

    cout << "Hard phi integral: "
         << hHardPhi->Integral("width") << endl;

    cout << "Soft phi integral: "
         << hSoftPhi->Integral("width") << endl;

    cout << "Hard multiplicity integral: "
         << hHardN->Integral("width") << endl;

    cout << "Soft multiplicity integral: "
         << hSoftN->Integral("width") << endl;

    
    hHardPt->SetLineColor(kBlue + 1);
    hSoftPt->SetLineColor(kRed + 1);

    hHardEta->SetLineColor(kBlue + 1);
    hSoftEta->SetLineColor(kRed + 1);

    hHardPhi->SetLineColor(kBlue + 1);
    hSoftPhi->SetLineColor(kRed + 1);

    hHardN->SetLineColor(kBlue + 1);
    hSoftN->SetLineColor(kRed + 1);

    // Line thickness

    hHardPt->SetLineWidth(2);
    hSoftPt->SetLineWidth(2);

    hHardEta->SetLineWidth(2);
    hSoftEta->SetLineWidth(2);

    hHardPhi->SetLineWidth(2);
    hSoftPhi->SetLineWidth(2);

    hHardN->SetLineWidth(2);
    hSoftN->SetLineWidth(2);

    
    TCanvas *c1 = new TCanvas(
        "c1", "Particle pT", 1100, 550
    );

    c1->Divide(2, 1);

    c1->cd(1);
    gPad->SetTicks(1, 1);
    gPad->SetLeftMargin(0.23);
    gPad->SetBottomMargin(0.14);
    hHardN->GetYaxis()->SetTitleOffset(2.0);
    hHardN->GetYaxis()->SetTitleSize(0.045);
    gPad->SetLogy();
    hHardPt->Draw("HIST");


    c1->cd(2);
    gPad->SetTicks(1, 1);
    gPad->SetLeftMargin(0.23);
    gPad->SetBottomMargin(0.14);
    gPad->SetLogy();
    c1->cd(2);
    gPad->SetTicks(1, 1);
    hSoftN->GetYaxis()->SetTitleOffset(2.0);
    hSoftN->GetYaxis()->SetTitleSize(0.045);
    hSoftPt->Draw("HIST");

    c1->cd(2);
    gPad->SetTicks(1, 1);
    c1->SaveAs(Form("%s/event_quality_1.png", outDir));
    TCanvas *c2 = new TCanvas(
        "c2", "Particle eta", 1100, 550
    );

    c2->Divide(2, 1);

    c2->cd(1);
    gPad->SetTicks(1, 1);
    gPad->SetLeftMargin(0.23);
    gPad->SetBottomMargin(0.14);
    hHardN->GetYaxis()->SetTitleOffset(2.0);
    hHardN->GetYaxis()->SetTitleSize(0.045);
    hHardEta->Draw("HIST");

    c2->cd(2);
    gPad->SetTicks(1, 1);
    gPad->SetLeftMargin(0.23);
    gPad->SetBottomMargin(0.14);
    hSoftN->GetYaxis()->SetTitleOffset(2.0);
    hSoftN->GetYaxis()->SetTitleSize(0.045);
    hSoftEta->Draw("HIST");
    c2->SaveAs(Form("%s/event_quality_2.png", outDir));

    
    TCanvas *c3 = new TCanvas(
        "c3", "Particle phi", 1100, 550
    );

    c3->Divide(2, 1);

    c3->cd(1);
    hHardPhi->SetMinimum(0);
    hHardPhi->SetMaximum(400);
    gPad->SetTicks(1, 1);
    gPad->SetLeftMargin(0.23);
    gPad->SetBottomMargin(0.14);
    hHardN->GetYaxis()->SetTitleOffset(2.0);
    hHardN->GetYaxis()->SetTitleSize(0.045);
    hHardPhi->Draw("HIST");

    c3->cd(2);
    hSoftPhi->SetMinimum(0);
    hSoftPhi->SetMaximum(400);
    gPad->SetTicks(1, 1);
    gPad->SetLeftMargin(0.23);
    gPad->SetBottomMargin(0.14);
    hSoftN->GetYaxis()->SetTitleOffset(2.0);
    hSoftN->GetYaxis()->SetTitleSize(0.045);


    hSoftPhi->Draw("HIST");
    c3->SaveAs(Form("%s/event_quality_3.png", outDir));
    // --------------------------------------------------
    // 13. Draw multiplicity distributions
    // --------------------------------------------------

    TCanvas *c4 = new TCanvas(
        "c4", "Particle multiplicity", 1100, 550
    );

    c4->Divide(2, 1);

    c4->cd(1);
    gPad->SetTicks(1, 1);
    gPad->SetLeftMargin(0.23);
    gPad->SetBottomMargin(0.14);
    hHardN->GetXaxis()->SetNdivisions(5, 0, 0);
    hHardN->GetYaxis()->SetTitleOffset(2.0);
    hHardN->GetYaxis()->SetTitleSize(0.045);

    hHardN->Draw("HIST");

    c4->cd(2);
    gPad->SetTicks(1, 1);
    gPad->SetLeftMargin(0.23);
    gPad->SetBottomMargin(0.14);
    hSoftN->GetXaxis()->SetNdivisions(5, 0, 0);
    hSoftN->GetYaxis()->SetTitleOffset(2.0);
    hSoftN->GetYaxis()->SetTitleSize(0.045);


    hSoftN->Draw("HIST");
    c4->SaveAs(Form("%s/event_quality_4.png", outDir));

    // Refresh canvases

    c1->Update();
    c2->Update();
    c3->Update();
    c4->Update();
}

