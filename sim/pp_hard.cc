#include "Pythia8/Pythia.h"
#include "Pythia8/HeavyIons.h"
#include "Pythia8Plugins/InputParser.h"
#include "hera.h"
#include <chrono>
#ifdef RIVET
#include "Pythia8Plugins/Pythia8Rivet.h"
#endif
#ifdef PY8ROOT
#include "TSystem.h"
#include "TTree.h"
#include "TFile.h"
#include <TTimeStamp.h>
#include <TString.h>
#include <string>
#endif

using namespace Pythia8;

int main(int argc, char* argv[]) {

    // Generator.
  Pythia pythia;

  // Usage: ./pp_hard [nEvents] [output_prefix] [seed]
  // Defaults reproduce the previous behaviour: 1e6 events, file name
  // pp_hard<sec><nanosec>.root. The old seed was TTimeStamp::GetTime(),
  // i.e. the time of day as HHMMSS, which repeats every day; the default
  // now derives the seed from the full timestamp. Pass a seed for
  // reproducible production.
  TTimeStamp* T = new TTimeStamp();
  TString sTime = to_string(T->GetSec())+to_string(T->GetNanoSec());
  long long defaultSeed =
    ((long long)T->GetSec() * 1000LL + T->GetNanoSec() / 1000000) % 900000000LL;
  long long seed = (argc > 3) ? atoll(argv[3]) : defaultSeed;
  string sPyt = "Random:seed = " + to_string(seed);
  pythia.readString("Random:setSeed = on");
  pythia.readString(sPyt);
  cout << "Pythia seed: " << seed << endl;


  // Decrease the output.
  pythia.readString("Init:showChangedSettings = off");
  pythia.readString("Init:showChangedParticleData = off");
  pythia.readString("Next:numberCount = 0");
  pythia.readString("Next:numberShowInfo = 0");
  pythia.readString("Next:numberShowProcess = 3");
  pythia.readString("Next:numberShowEvent = 3");

  // Set up pbpb  beams, enable photoproduction
  pythia.readString("Beams:frameType = 1");
  pythia.readString("Beams:eCM=5360");  // Pb-Pb energy of Run 3 (was 13600 before 2026-12-03)
  pythia.readString("Beams:idA =2212");
  pythia.readString("Beams:idB = 2212");
 // pythia.readString("HeavyIon:mode =2");

  // Kinematical cuts. I am commenting this out as I think we don't need these for 
 // pythia.readString("Photon:Q2max = 2.0");
 //pythia.readString("Photon:Wmin  = 10.0");

  // Relevant processes for photoproduction.I am not sure if I have to deleted or modify this part or not. just leave it.
  pythia.readString("HardQCD:all = on");
  pythia.readString("PhaseSpace:pTHatMin = 40.0");
  // Uncomment if interested also direct contribution.
  // pythia.readString("PhotonParton:all = on");
  
  // For photon-proton increase pT0Ref (for better agreement with HERA data).
 // pythia.readString("MultipartonInteractions:pT0Ref = 3.00");

  int nTotal = 0;
  int nEvent = (argc > 1) ? atoi(argv[1]) : 1000000;
  bool root = true;
  bool doLog = false;
  string out = (argc > 2) ? string(argv[2]) : "pp_hard"+string(sTime.Data());

  // Root initialization
  #ifdef PY8ROOT
  TFile* file;
  RootEvent* re;
  TTree* tree;
  #endif
  if (root) {
   // First test if root is available on system.
   #ifndef PY8ROOT
        cout << "Option Main::writeRoot = on requires a working,\n"
                "linked Root installation." << endl;
        return 1;
   #else
   string op = (out == "" ? "pythia.root" : out + ".root");
   file = TFile::Open(op.c_str(),"recreate" );
   re = new RootEvent();
   tree = new TTree("t","Pythia8 event tree");
   tree->Branch("events",&re);
   #endif
  }

  // Logfile initialization.
  ofstream logBuf;
  std::streambuf* oldCout;
  if(doLog) {
    oldCout = cout.rdbuf(logBuf.rdbuf());
    logBuf.open((out == "" ? "pythia.log" : out + ".log"));
  }
  // Option to trash the splash screen.
  ostream cnull(NULL);
  // If Pythia fails to initialize, exit with error.
  if (!pythia.init()) return 1;
  nTotal++;
  auto startAllEvents = std::chrono::high_resolution_clock::now();
  for ( int iEvent = 0; iEvent < nEvent; ++iEvent ) {
    auto startThisEvent = std::chrono::high_resolution_clock::now();
    if ( !pythia.next() ) {
      continue;
    }
    auto stopThisEvent = std::chrono::high_resolution_clock::now();
    auto eventTime = std::chrono::duration_cast<std::chrono::milliseconds>
      (stopThisEvent - startThisEvent);
    double tt = eventTime.count();
    #ifdef PY8ROOT
    if (root) {
      // If we want to write a root file, the event must be skimmed here.
      Event& evHelp = pythia.event;
      bool fillTree = re->init(&pythia.info);

     // if(re->Q2 < 1) {

	//iEvent--;
	//continue;
      //}
      vector<RootTrack> rts;
      for(int i = 0; i < pythia.event.size(); ++i) {
        RootTrack t;
        Particle& p = pythia.event[i];           
        // Any particle cuts and further track definitions should
        // be implemented in the RootTrack class by the user.
        if (t.init(p)) rts.push_back(t);
      }
      //bool fillTree = re->init(&pythia.info)
      re->tracks = rts;
      if(fillTree) tree->Fill();
    }
    #endif
    }
  pythia.stat();
  #ifdef PY8ROOT
  if (root) {
   tree->Print();
   tree->Write();
   delete file;
   delete re;
  }
  #endif
  auto stopAllEvents = std::chrono::high_resolution_clock::now();
  auto durationAll = std::chrono::duration_cast<std::chrono::milliseconds>
    (stopAllEvents - startAllEvents);
  // Put cout back in its place.
  if (doLog) cout.rdbuf(oldCout);

  cout << nEvent << "vs " << nTotal << endl;
  
  return 0;
}
