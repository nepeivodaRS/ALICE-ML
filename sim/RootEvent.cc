// RootEvent.cc is a part of the PYTHIA event generator.
// Copyright (C) 2025 Torbjorn Sjostrand.
// PYTHIA is licenced under the GNU GPL v2 or later, see COPYING for details.
// Please respect the MCnet Guidelines, see GUIDELINES for details
// ROOT is (c) the ROOT team. See https://root.cern.ch/.

// Authors: Christian Bierlich <christian.bierlich@fysik.lu.se>

// This is a minimal file which allows a PYTHIA independent ROOT dictionary
// to be generated for the classes RootEvent and RootTrack, as defined
// in main144

#include "RootEvent.h"

// Minimal. No references to Pythia.
ClassImp(RootTrack)
ClassImp(RootJet)
ClassImp(RootEvent)
