#include <TFile.h>
#include <TTree.h>
#include <TTreeReader.h>
#include <TTreeReaderArray.h>
#include <TEveManager.h>
#include <TEveLine.h>
#include <TEvePointSet.h>
#include <TEveGeoShape.h>
#include <TGeoTube.h>
#include <TGeoMatrix.h>
#include <TColor.h>
#include <iostream>
#include <cmath>
#include <cstdlib>
#include <TEveText.h>
#include <TGLAnnotation.h>
#include <TGLViewer.h>



// ============================================================

// 1. PARTICLE CHARGE

// ============================================================



int particleChargeSign(int pid)

{

int a = std::abs(pid);



       if (a == 11 || a == 13)

           return (pid > 0) ? -1 : +1;



       if (a == 211 || a == 321 || a == 2212)

           return (pid > 0) ? +1 : -1;



       return 0;

}





// ============================================================

// 2. DRAW CYLINDRICAL VISUAL BOUNDARY

// ============================================================



void drawCollisionCylinder(double radius, double halfLength)

{

const int nPhi = 120;



const double zValues[2] = {

           -halfLength, halfLength

       };



// Three circular rings

       for (int iz = 0; iz < 2; ++iz)

       {

           TEveLine* ring =

               new TEveLine("Cylindrical volume", nPhi + 1);



           ring->SetLineColor(kGray + 1);

           ring->SetLineWidth(1);



           for (int i = 0; i <= nPhi; ++i)

           {

double phi = 2.0 * M_PI * i / nPhi;



               ring->SetNextPoint(

                   radius * std::cos(phi),

                   radius * std::sin(phi),

                   zValues[iz]

               );

           }



           gEve->AddElement(ring);

       }



}





// ============================================================

// 3. DRAW PARTICLE TRAJECTORIES

// ============================================================



void drawParticleTracks(

       TTreeReaderArray<Double_t>& eta,

       TTreeReaderArray<Double_t>& phi,

       TTreeReaderArray<Double_t>& pt,

       TTreeReaderArray<Int_t>& pid,

bool isHard,

double magneticField,

double cylinderRadius,

double cylinderHalfLength,

double maxPath,

double pathStep,

int& totalParticles,

int& chargedAccepted,

int& tracksDrawn

)

{

int nSteps = static_cast<int>(maxPath / pathStep);



       for (int i = 0; i < eta.GetSize(); ++i)

       {

           ++totalParticles;



const double particlePt = pt[i];

const double particleEta = eta[i];

const double particlePhi = phi[i];



const int charge = particleChargeSign(pid[i]);



// Only charged particles produce curved tracks

           if (charge == 0 || particlePt <= 0.0)

               continue;



// Central acceptance

           if (std::abs(particleEta) >= 0.9)

               continue;



           ++chargedAccepted;



// Helix radius in cm

const double rho =

               particlePt / (0.00299792458 * magneticField);



           if (!std::isfinite(rho) || rho <= 0.0)

               continue;



           TEveLine* track =

               new TEveLine("Charged particle trajectory", nSteps + 1);



// Hard and soft particles have different colour schemes

           if (isHard)

           {

               track->SetLineColor(kRed + 1);

           }

           else

           {

// Soft background particles

               track->SetLineColor(kYellow);

           }



           track->SetLineWidth(2);



bool hasPoint = false;



// s is transverse arc length

           for (int j = 0; j <= nSteps; ++j)

           {

const double s = j * pathStep;



const double angle =

                   particlePhi - charge * s / rho;



const double x =

                   charge * rho *

                   (std::sin(particlePhi) - std::sin(angle));



const double y =

                   charge * rho *

                   (std::cos(angle) - std::cos(particlePhi));



const double z =

                   s * std::sinh(particleEta);



// Stop at the cylindrical boundary

               if (x*x + y*y >

                       cylinderRadius * cylinderRadius ||

                   std::abs(z) > cylinderHalfLength)

               {

                   break;

               }



               track->SetNextPoint(x, y, z);

               hasPoint = true;

           }



           if (hasPoint)

           {

               gEve->AddElement(track);

               ++tracksDrawn;

           }

           else

           {

               delete track;

           }

       }

}





// ============================================================

// 4. DRAW JET CONE

// ============================================================

//

// The cone axis is determined by the actual FastJet eta and phi.

// The opening angle approximately represents the R=0.4 jet area.

// This is a visual approximation of the eta-phi jet boundary.

// ============================================================



void drawJetCone(
    double jetEta,
    double jetPhi,
    double jetRadius,
    double length,
    Color_t color,
    const char* name
)
{
    // Convert jet eta and phi into a 3D unit direction.
    const double theta = 2.0 * std::atan(std::exp(-jetEta));

    const double ax = std::sin(theta) * std::cos(jetPhi);
    const double ay = std::sin(theta) * std::sin(jetPhi);
    const double az = std::cos(theta);

    // Build two perpendicular unit vectors around the jet axis.
    double ref[3] = {0.0, 0.0, 1.0};
    if (std::abs(az) > 0.95) {
        ref[0] = 0.0;
        ref[1] = 1.0;
        ref[2] = 0.0;
    }

    double u[3] = {
        ay * ref[2] - az * ref[1],
        az * ref[0] - ax * ref[2],
        ax * ref[1] - ay * ref[0]
    };

    const double uNorm = std::sqrt(
        u[0] * u[0] + u[1] * u[1] + u[2] * u[2]
    );
    for (int i = 0; i < 3; ++i)
        u[i] /= uNorm;

    double v[3] = {
        ay * u[2] - az * u[1],
        az * u[0] - ax * u[2],
        ax * u[1] - ay * u[0]
    };

    // Approximate the R=0.4 opening angle for this jet direction.
    const double openingAngle =
        std::atan(jetRadius / std::cosh(jetEta));
    const double coneRadius = length * std::tan(openingAngle);

    // Solid cone: tip at the collision vertex, base at distance 'length'.
    TGeoCone* cone = new TGeoCone(
        name,
        length / 2.0,
        0.0, 0.0,
        0.0, coneRadius
    );

    // Rotation matrix: its local z-axis is aligned with the jet axis.
    Double_t rotation[9] = {
        u[0], v[0], ax,
        u[1], v[1], ay,
        u[2], v[2], az
    };

    Double_t translation[3] = {
        length * ax / 2.0,
        length * ay / 2.0,
        length * az / 2.0
    };

    TGeoHMatrix* transform = new TGeoHMatrix();
    transform->SetRotation(rotation);
    transform->SetTranslation(translation);

    TEveGeoShape* filledCone = new TEveGeoShape(name);
    filledCone->SetShape(cone);
    filledCone->SetTransMatrix(*transform);
    filledCone->SetMainColor(color);
    filledCone->SetMainTransparency(45);
    filledCone->SetNSegments(60);

    gEve->AddElement(filledCone);
}


// Usage (ROOT prompt, needs TEve / OpenGL):
//   .x macros/alice_detec.C("path/pp_hard.root", "path/pp_soft.root", "path/cosmos_dataset.root")
// Draws hard event 0, the first 20 soft events, and jet-tree entry 0. These
// match only because event_id of entry 0 is 0; see CODE_REVIEW.md.
void alice_detec(const char *hardPath = "pp_hard.root",
                 const char *softPath = "pp_soft.root",
                 const char *jetPath  = "cosmos_dataset.root")

{

// --------------------------------------------------------

// Open hard pp file

// --------------------------------------------------------



       TFile* hardFile =

           TFile::Open(hardPath, "READ");



       if (!hardFile || hardFile->IsZombie())

       {

           std::cerr << "ERROR: Cannot open pp_hard.root"

                     << std::endl;

           return;

       }



       TTree* hardTree =

           dynamic_cast<TTree*>(hardFile->Get("t"));



       if (!hardTree)

       {

           std::cerr << "ERROR: Hard tree 't' not found!"

                     << std::endl;

           hardFile->Close();

           return;

       }





// --------------------------------------------------------

// Open soft pp file

// --------------------------------------------------------



       TFile* softFile =

           TFile::Open(softPath, "READ");



       if (!softFile || softFile->IsZombie())

       {

           std::cerr << "ERROR: Cannot open pp_soft.root"

                     << std::endl;

           hardFile->Close();

           return;

       }



       TTree* softTree =

           dynamic_cast<TTree*>(softFile->Get("t"));



       if (!softTree)

       {

           std::cerr << "ERROR: Soft tree 't' not found!"

                     << std::endl;



           hardFile->Close();

           softFile->Close();

           return;

       }





// --------------------------------------------------------

// Open FastJet output

// --------------------------------------------------------



       TFile* jetFile =

           TFile::Open(jetPath, "READ");



       if (!jetFile || jetFile->IsZombie())

       {

           std::cerr << "ERROR: Cannot open cosmos_dataset.root"

                     << std::endl;



           hardFile->Close();

           softFile->Close();

           return;

       }



       TTree* jetTree =

           dynamic_cast<TTree*>(jetFile->Get("jets"));



       if (!jetTree)

       {

           std::cerr << "ERROR: Tree 'jets' not found!"

                     << std::endl;



           hardFile->Close();

           softFile->Close();

           jetFile->Close();

           return;

       }



       if (jetTree->GetEntries() < 1)

       {

           std::cerr << "ERROR: No jet entries found!"

                     << std::endl;



           hardFile->Close();

           softFile->Close();

           jetFile->Close();

           return;

       }





// --------------------------------------------------------

// Read actual FastJet values for event 0

// --------------------------------------------------------



       Long64_t event_id = -1;



double pp_jet_pt = 0.0;

double pp_jet_eta = 0.0;

double pp_jet_phi = 0.0;



double combined_jet_pt = 0.0;

double combined_jet_eta = 0.0;

double combined_jet_phi = 0.0;



       jetTree->SetBranchAddress("event_id", &event_id);



       jetTree->SetBranchAddress("pp_jet_pt", &pp_jet_pt);

       jetTree->SetBranchAddress("pp_jet_eta", &pp_jet_eta);

       jetTree->SetBranchAddress("pp_jet_phi", &pp_jet_phi);



       jetTree->SetBranchAddress(

           "combined_jet_pt", &combined_jet_pt

       );



       jetTree->SetBranchAddress(

           "combined_jet_eta", &combined_jet_eta

       );



       jetTree->SetBranchAddress(

           "combined_jet_phi", &combined_jet_phi

       );



       jetTree->GetEntry(0);





// --------------------------------------------------------

// Initialize event display

// --------------------------------------------------------



       if (!gEve)

           TEveManager::Create();



       gEve->GetEventScene()->DestroyElements();





// --------------------------------------------------------

// Particle readers: hard event

// --------------------------------------------------------



       TTreeReader hardReader(hardTree);



       TTreeReaderArray<Double_t> hardEta(

           hardReader, "tracks.eta"

       );



       TTreeReaderArray<Double_t> hardPhi(

           hardReader, "tracks.phi"

       );



       TTreeReaderArray<Double_t> hardPt(

           hardReader, "tracks.pT"

       );



       TTreeReaderArray<Int_t> hardPid(

           hardReader, "tracks.pid"

       );





// --------------------------------------------------------

// Particle readers: soft events

// --------------------------------------------------------



       TTreeReader softReader(softTree);



       TTreeReaderArray<Double_t> softEta(

           softReader, "tracks.eta"

       );



       TTreeReaderArray<Double_t> softPhi(

           softReader, "tracks.phi"

       );



       TTreeReaderArray<Double_t> softPt(

           softReader, "tracks.pT"

       );



       TTreeReaderArray<Int_t> softPid(

           softReader, "tracks.pid"

       );





// --------------------------------------------------------

// Display parameters

// --------------------------------------------------------



const int numberOfSoftEvents = 20;



const double magneticField = 0.5;



const double cylinderRadius = 250.0;

const double cylinderHalfLength = 250.0;



const double maxPath = 250.0;

const double pathStep = 1.0;



const double jetRadius = 0.4;

const double coneLength = 170.0;





// --------------------------------------------------------

// Draw cylindrical boundary

// --------------------------------------------------------



       drawCollisionCylinder(

           cylinderRadius,

           cylinderHalfLength

       );





// --------------------------------------------------------

// Draw collision vertex

// --------------------------------------------------------



       TEvePointSet* vertex =

           new TEvePointSet("Collision vertex");



       vertex->SetNextPoint(0.0, 0.0, 0.0);



       vertex->SetMarkerColor(kWhite);

       vertex->SetMarkerStyle(20);

       vertex->SetMarkerSize(1.5);



       gEve->AddElement(vertex);





// --------------------------------------------------------

// Draw hard event: event 0

// --------------------------------------------------------



int hardTotal = 0;

int hardCharged = 0;

int hardDrawn = 0;



       if (!hardReader.Next())

       {

           std::cerr << "ERROR: Could not read hard event 0!"

                     << std::endl;



           hardFile->Close();

           softFile->Close();

           jetFile->Close();

           return;

       }



       drawParticleTracks(

           hardEta,

           hardPhi,

           hardPt,

           hardPid,

           true,

           magneticField,

           cylinderRadius,

           cylinderHalfLength,

           maxPath,

           pathStep,

           hardTotal,

           hardCharged,

           hardDrawn

       );





// --------------------------------------------------------

// Draw first 20 soft-QCD events

// --------------------------------------------------------



int softTotal = 0;

int softCharged = 0;

int softDrawn = 0;



int softEventsRead = 0;



       while (softEventsRead < numberOfSoftEvents &&

              softReader.Next())

       {

           drawParticleTracks(

               softEta,

               softPhi,

               softPt,

               softPid,

               false,

               magneticField,

               cylinderRadius,

               cylinderHalfLength,

               maxPath,

               pathStep,

               softTotal,

               softCharged,

               softDrawn

           );



           ++softEventsRead;

       }





// --------------------------------------------------------

// Draw original hard pp jet cone

// --------------------------------------------------------



       drawJetCone(

           pp_jet_eta,

           pp_jet_phi,

           jetRadius,

           coneLength,

           kRed,

           "Original hard pp jet"

       );





// --------------------------------------------------------

// Draw matched combined jet cone

// --------------------------------------------------------



       drawJetCone(

           combined_jet_eta,

           combined_jet_phi,

           jetRadius,

           coneLength,

           kBlue,

           "Combined jet"

       );





// --------------------------------------------------------

// Update display

// --------------------------------------------------------
// Event information: fixed 2D screen overlay

TGLViewer* glViewer = gEve->GetDefaultGLViewer();

TGLAnnotation* eventInfo = new TGLAnnotation(
    glViewer,
    "Event generator: PYTHIA 8\n"
    "Collision system: pp\n"
    "Collision energy: 5.02 TeV",
    0.64, 0.20
);

eventInfo->SetTextColor(kWhite);
eventInfo->SetBackColor(kBlack);
eventInfo->SetTransparency(100);
eventInfo->SetUseColorSet(kFALSE);
eventInfo->SetTextSize(0.050);
eventInfo->SetAllowClose(kFALSE);


       gEve->Redraw3D(kTRUE);
gSystem->ProcessEvents();
gSystem->Sleep(2000);
gSystem->ProcessEvents();
gEve->GetDefaultGLViewer()->SavePicture("detector.png");


// --------------------------------------------------------

// Print information

// --------------------------------------------------------



       std::cout << "\n";

       std::cout << "============================================\n";

       std::cout << "          PYTHIA EVENT DISPLAY\n";

       std::cout << "============================================\n";



       std::cout << "Event generator: PYTHIA 8\n";

       std::cout << "Collision system: pp\n";

       std::cout << "Collision energy: 5.02 TeV\n\n";



       std::cout << "Hard event displayed: 0\n";

       std::cout << "Soft events overlaid: "

                 << softEventsRead << "\n\n";



       std::cout << "Hard particles: " << hardTotal << "\n";

       std::cout << "Hard charged accepted: "

                 << hardCharged << "\n";

       std::cout << "Hard tracks drawn: "

                 << hardDrawn << "\n\n";



       std::cout << "Soft particles: " << softTotal << "\n";

       std::cout << "Soft charged accepted: "

                 << softCharged << "\n";

       std::cout << "Soft tracks drawn: "

                 << softDrawn << "\n\n";



       std::cout << "Original pp jet:\n";

       std::cout << "  pT  = " << pp_jet_pt << " GeV\n";

       std::cout << "  eta = " << pp_jet_eta << "\n";

       std::cout << "  phi = " << pp_jet_phi << "\n\n";



       std::cout << "Combined jet:\n";

       std::cout << "  pT  = " << combined_jet_pt << " GeV\n";

       std::cout << "  eta = " << combined_jet_eta << "\n";

       std::cout << "  phi = " << combined_jet_phi << "\n\n";



       std::cout << "Jet radius: " << jetRadius << "\n";

       std::cout << "Assumed magnetic field: "

                 << magneticField << " T\n";



       std::cout << "============================================\n";





// --------------------------------------------------------

// Close files

// --------------------------------------------------------



       hardFile->Close();

       softFile->Close();

       jetFile->Close();

}









