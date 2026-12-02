#!/usr/bin/env bash
# LEGO event displays of anti-kT jets: hard event alone and with N = 20, 60, 100 soft events.
# Usage, from anywhere:
#   macros/run_jet_lego.sh [events] [outdir]   (recompiles the macro each time, a few seconds)
#     events : "auto" (default: first dijet, three-jet and high-pT event) or hard-event indices "12,345"
#     outdir : default $ALICE_ML_OUTPUT/jet_lego
# Needs root, sim/libRootEvent.so (make -C sim libRootEvent.so) and, from config/env.sh or the
# environment: FASTJET_PREFIX, PP_HARD_FILE, PP_SOFT_FILE. Optional: PLOT_HELPERS (folder with
# plotFuncs.h), ALICE_ML_DATA (to cross-check against ml_dataset{20,60,100}.root).
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f config/env.sh ]; then source config/env.sh; fi

: "${FASTJET_PREFIX:?set FASTJET_PREFIX (config/env.sh)}"
: "${PP_HARD_FILE:?set PP_HARD_FILE (config/env.sh)}"
: "${PP_SOFT_FILE:?set PP_SOFT_FILE (config/env.sh)}"
EVENTS="${1:-auto}"
OUTDIR="${2:-${ALICE_ML_OUTPUT:-output}/jet_lego}"
DATASET=""
if [ -n "${ALICE_ML_DATA:-}" ]; then DATASET="$ALICE_ML_DATA/ml_dataset%d.root"; fi
INCLUDES="-I$PWD/sim -I$FASTJET_PREFIX/include"
if [ -n "${PLOT_HELPERS:-}" ]; then INCLUDES="$INCLUDES -I$PLOT_HELPERS"; fi

if [ ! -f sim/libRootEvent.so ]; then make -C sim libRootEvent.so; fi

root -l -b -q \
  -e "gSystem->Load(\"$FASTJET_PREFIX/lib/libfastjet\");" \
  -e 'gSystem->Load("sim/libRootEvent.so");' \
  -e "gSystem->AddIncludePath(\"$INCLUDES\");" \
  -e "gSystem->AddLinkedLibs(\"-L$FASTJET_PREFIX/lib -lfastjet\");" \
  -e ".x macros/jet_lego.C++(\"$PP_HARD_FILE\", \"$PP_SOFT_FILE\", \"$OUTDIR\", \"$EVENTS\", \"$DATASET\")"
