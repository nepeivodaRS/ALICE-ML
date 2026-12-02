#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <string>

#include <TFile.h>
#include <TTree.h>

#include "fastjet/PseudoJet.hh"
#include "fastjet/ClusterSequence.hh"
#include "fastjet/JetDefinition.hh"

#include "RootEvent.h"

using namespace std;
using namespace fastjet;

// Usage: ./cosmos_dataset [hard.root] [soft.root] [output.root] [N_soft_per_hard]
int main(int argc, char *argv[]) {

    const std::string hardPath = (argc > 1) ? argv[1] : "pp_hard.root";
    const std::string softPath = (argc > 2) ? argv[2] : "pp_soft.root";
    const std::string outPath  = (argc > 3) ? argv[3] : "cosmos_dataset.root";
    const int nSoftArg         = (argc > 4) ? std::atoi(argv[4]) : 20;

    cout << "Hard file: " << hardPath << "\nSoft file: " << softPath
         << "\nOutput:    " << outPath << "\nN soft:    " << nSoftArg << endl;


    // ============================================================
    // 1. OPEN HARD PP EVENT FILE
    // ============================================================

    TFile *hardFile = TFile::Open(hardPath.c_str(), "READ");

    if (!hardFile || hardFile->IsZombie()) {
        cerr << "Could not open pp_hard.root" << endl;
        return 1;
    }

    TTree *hardTree = nullptr;
    hardFile->GetObject("t", hardTree);

    if (!hardTree) {
        cerr << "Could not find TTree t in pp_hard.root" << endl;
        return 1;
    }

    cout << "Hard events: " << hardTree->GetEntries() << endl;


    // ============================================================
    // 2. OPEN SOFT PP EVENT FILE
    // ============================================================

    TFile *softFile = TFile::Open(softPath.c_str(), "READ");

    if (!softFile || softFile->IsZombie()) {
        cerr << "Could not open pp_soft.root" << endl;
        return 1;
    }

    TTree *softTree = nullptr;
    softFile->GetObject("t", softTree);

    if (!softTree) {
        cerr << "Could not find TTree t in pp_soft.root" << endl;
        return 1;
    }

    cout << "Soft events: " << softTree->GetEntries() << endl;


    // ============================================================
    // 3. CONNECT ROOT EVENTS
    // ============================================================

    RootEvent *hardEvent = nullptr;
    RootEvent *softEvent = nullptr;

    hardTree->SetBranchAddress("events", &hardEvent);
    softTree->SetBranchAddress("events", &softEvent);

    Long64_t nEvents = hardTree->GetEntries();


    // ============================================================
    // 4. CREATE OUTPUT ROOT FILE
    // ============================================================

    TFile *outputFile = TFile::Open(outPath.c_str(), "RECREATE");

    if (!outputFile || outputFile->IsZombie()) {
        cerr << "Could not create cosmos_dataset.root" << endl;
        return 1;
    }

    // IMPORTANT: Tree name is now "jets"
    TTree *outputTree = new TTree(
        "jets", "jet reconstruction dataset"
    );


    // ============================================================
    // 5. ORIGINAL ML DATASET VARIABLES
    // ============================================================

    double pt_jet;
    outputTree->Branch("pt_jet", &pt_jet);

    double pt_leading;
    outputTree->Branch("pt_leading", &pt_leading);

    double pt_soft_sum;
    outputTree->Branch("pt_soft_sum", &pt_soft_sum);

    double ppTruth;
    outputTree->Branch("ppTruth", &ppTruth);

    double PbPbtruth;
    outputTree->Branch("PbPbtruth", &PbPbtruth);


    // ============================================================
    // 6. JET INFORMATION FOR 3D EVENT DISPLAY
    // ============================================================

    // Event identifier
    Long64_t event_id;
    outputTree->Branch("event_id", &event_id);

    // Original hard pp jet
    double pp_jet_pt;
    double pp_jet_eta;
    double pp_jet_phi;

    outputTree->Branch("pp_jet_pt", &pp_jet_pt);
    outputTree->Branch("pp_jet_eta", &pp_jet_eta);
    outputTree->Branch("pp_jet_phi", &pp_jet_phi);

    // Matched combined hard + soft jet
    double combined_jet_pt;
    double combined_jet_eta;
    double combined_jet_phi;

    outputTree->Branch("combined_jet_pt", &combined_jet_pt);
    outputTree->Branch("combined_jet_eta", &combined_jet_eta);
    outputTree->Branch("combined_jet_phi", &combined_jet_phi);


    // ============================================================
    // 7. JET AND SOFT EVENT SETTINGS
    // ============================================================

    int N = nSoftArg;
    double R = 0.4;

    Long64_t NsoftEntries = softTree->GetEntries();
    Long64_t Nsoft = -1;

    JetDefinition jetDefinition(antikt_algorithm, R);


    // ============================================================
    // 8. LOOP OVER HARD PP EVENTS
    // ============================================================

    for (Long64_t i = 0; i < nEvents; ++i) {

        event_id = i;

        hardTree->GetEntry(i);

        vector<PseudoJet> hardParticles;

        for (const auto &track : hardEvent->tracks) {

            double px = track.pT * cos(track.phi);
            double py = track.pT * sin(track.phi);
            double pz = track.pT * sinh(track.eta);
            double E  = track.pT * cosh(track.eta);

            hardParticles.push_back(
                PseudoJet(px, py, pz, E)
            );
        }


        // ========================================================
        // 9. RECONSTRUCT ORIGINAL HARD PP JETS
        // ========================================================

        ClusterSequence hardCluster(
            hardParticles, jetDefinition
        );

        vector<PseudoJet> hardJets =
            sorted_by_pt(hardCluster.inclusive_jets());

        if (hardJets.empty()) continue;

        PseudoJet ppJet = hardJets[0];

        // Keep truth jets above 30 GeV and |eta| < 2

        if (ppJet.pt() < 30.0) continue;
        if (abs(ppJet.eta()) >= 2.0) continue;

        ppTruth = ppJet.pt();
        pt_jet = ppJet.pt();

        // Store original pp jet information

        pp_jet_pt  = ppJet.pt();
        pp_jet_eta = ppJet.eta();
        pp_jet_phi = ppJet.phi_std();


        // ========================================================
        // 10. FIND LEADING CONSTITUENT PT
        // ========================================================

        pt_leading = 0.0;

        for (const auto &constituent : ppJet.constituents()) {

            if (constituent.pt() > pt_leading) {
                pt_leading = constituent.pt();
            }
        }


        // ========================================================
        // 11. CALCULATE SOFT PARTICLE PT INSIDE ORIGINAL JET CONE
        // ========================================================

        pt_soft_sum = 0.0;

        vector<PseudoJet> combinedParticles = hardParticles;

        // Add the first N sequential soft-QCD events

        for (int j = 0; j < N; ++j) {

            Nsoft++;

            if (Nsoft >= NsoftEntries) {
                Nsoft = 0;
            }

            softTree->GetEntry(Nsoft);

            for (const auto &track : softEvent->tracks) {

                double px = track.pT * cos(track.phi);
                double py = track.pT * sin(track.phi);
                double pz = track.pT * sinh(track.eta);
                double E  = track.pT * cosh(track.eta);

                PseudoJet softParticle(px, py, pz, E);

                // Calculate distance from original hard-jet axis

                double deltaEta = track.eta - ppJet.eta();
                double deltaPhi = ppJet.delta_phi_to(softParticle);

                double deltaR = sqrt(
                    deltaEta * deltaEta +
                    deltaPhi * deltaPhi
                );

                // Sum soft particle pT inside R = 0.4

                if (deltaR < R) {
                    pt_soft_sum += track.pT;
                }

                // Add every soft particle to combined event

                combinedParticles.push_back(softParticle);
            }
        }


        // ========================================================
        // 12. RECONSTRUCT COMBINED HARD + SOFT JETS
        // ========================================================

        ClusterSequence combinedCluster(
            combinedParticles, jetDefinition
        );

        vector<PseudoJet> combinedJets =
            sorted_by_pt(combinedCluster.inclusive_jets());


        // ========================================================
        // 13. MATCH COMBINED JET TO ORIGINAL HARD JET
        // ========================================================

        double minDeltaR = 999.0;
        int matchedJetIndex = -1;

        for (size_t k = 0; k < combinedJets.size(); ++k) {

            double deltaR = ppJet.delta_R(combinedJets[k]);

            if (deltaR < minDeltaR) {
                minDeltaR = deltaR;
                matchedJetIndex = k;
            }
        }

        // Require matching within DeltaR < 0.2

        if (matchedJetIndex < 0 || minDeltaR >= 0.2) {
            continue;
        }


        // ========================================================
        // 14. STORE MATCHED COMBINED JET INFORMATION
        // ========================================================

        PseudoJet matchedJet = combinedJets[matchedJetIndex];

        PbPbtruth = matchedJet.pt();

        combined_jet_pt  = matchedJet.pt();
        combined_jet_eta = matchedJet.eta();
        combined_jet_phi = matchedJet.phi_std();


        // ========================================================
        // 15. FILL OUTPUT TREE
        // ========================================================

        outputTree->Fill();
    }


    // ============================================================
    // 16. WRITE OUTPUT ROOT FILE
    // ============================================================

    outputFile->cd();

    outputTree->Write();

    Long64_t acceptedEntries = outputTree->GetEntries();

    outputFile->Close();

    hardFile->Close();
    softFile->Close();

    cout << "\n";
    cout << "============================================" << endl;
    cout << "DATASET GENERATION COMPLETED" << endl;
    cout << "============================================" << endl;

    cout << "Accepted entries: "
         << acceptedEntries << endl;

    cout << "Output file: " << outPath << endl;

    cout << "Output tree: jets" << endl;

    cout << "============================================" << endl;

    return 0;
}




