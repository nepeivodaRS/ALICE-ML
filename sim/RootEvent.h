#ifndef ROOTEVENT_H
#define ROOTEVENT_H

#include <vector>
#include "TObject.h"

// Only forward-declare Pythia if we compile with -DPY8ROOT
#ifdef PY8ROOT
namespace Pythia8 {
  class Particle;
  class Info;
  class Event;
}
#endif

// -------------------------------------------------------------------------
// RootTrack
// -------------------------------------------------------------------------
class RootTrack : public TObject {
public:
  double phi;
  double eta;
  double y;
  double pT;
  int    pid;

  RootTrack() : phi(0), eta(0), y(0), pT(0), pid(0) {}

#ifdef PY8ROOT
  // Defined in main145.cc when compiled with -DPY8ROOT
  bool init(Pythia8::Particle &p);
#endif

  ClassDef(RootTrack, 1)
};

class RootJet : public TObject {
public :
  double phi;
  double eta;
  double pT;
  RootJet() : phi(0), eta(0), pT(0) {}
  ClassDef(RootJet,1)
};
// -------------------------------------------------------------------------
// RootEvent
// -------------------------------------------------------------------------
class RootEvent : public TObject {
public:
  double Q2;
  double W2;
  double x;
  double yev;
  int nMPI;
  double weight;
  std::vector<RootTrack> tracks;
  std::vector<RootJet> jets;

  RootEvent() : Q2(0),W2(0),x(-1),yev(-1),nMPI(-1),weight(1.0) {}

#ifdef PY8ROOT
  bool init(const Pythia8::Info *infoPtr);
  bool init(const Pythia8::Info *infoPtr,
	    Pythia8::Event &event);
#endif

  ClassDef(RootEvent, 4)
};

#endif
