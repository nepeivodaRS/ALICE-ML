# Standalone build for the simulation and dataset programs.
# Needs root-config and fastjet-config in PATH and PYTHIA_PREFIX set
# (source config/env.sh first). Usage, from the repository root:
#   make -C sim            # dataset builders + libRootEvent.so
#   make -C sim pp_hard pp_soft   # Pythia generators (needs PYTHIA_PREFIX)
#
# Makefile.examples is the original Pythia examples Makefile from COSMOS, kept
# for reference only.

CXX       ?= g++
CXXFLAGS  += -O2 -std=c++17 -Wall
ROOTFLAGS := $(shell root-config --cflags)
ROOTLIBS  := $(shell root-config --libs)
FJFLAGS   := $(shell fastjet-config --cxxflags 2>/dev/null)
FJLIBS    := $(shell fastjet-config --libs 2>/dev/null)
PYTHIA_PREFIX ?= $(HOME)/software/pythia8317-install
PYFLAGS   := -I$(PYTHIA_PREFIX)/include
PYLIBS    := -L$(PYTHIA_PREFIX)/lib -Wl,-rpath,$(PYTHIA_PREFIX)/lib -lpythia8 -ldl

DATASETS  := ml_dataset cosmos_dataset randomcone_dataset jet_dataset response_dataset

all: libRootEvent.so $(DATASETS)

RootDict.cxx: RootEvent.h RootDictLinkDef.h
	rootcling -f $@ -c RootEvent.h RootDictLinkDef.h

libRootEvent.so: RootEvent.cc RootDict.cxx
	$(CXX) $(CXXFLAGS) -fPIC -shared $(ROOTFLAGS) $^ -o $@ $(ROOTLIBS)

$(DATASETS): %: %.cc RootEvent.cc RootDict.cxx
	$(CXX) $(CXXFLAGS) $(ROOTFLAGS) $(FJFLAGS) $< RootEvent.cc RootDict.cxx -o $@ $(ROOTLIBS) $(FJLIBS)

pp_hard pp_soft: %: %.cc hera.h RootEvent.cc RootDict.cxx
	$(CXX) $(CXXFLAGS) -DPY8ROOT $(PYFLAGS) $(ROOTFLAGS) $< RootEvent.cc RootDict.cxx -o $@ $(PYLIBS) $(ROOTLIBS)

clean:
	rm -f RootDict.cxx RootDict_rdict.pcm libRootEvent.so $(DATASETS) pp_hard pp_soft

.PHONY: all clean
