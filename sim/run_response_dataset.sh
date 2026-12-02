#!/usr/bin/env bash
# Builds response_dataset_N<N>.root (one row per pp jet, sim/response_dataset.cc) in parallel chunks of hard events
# and merges them with hadd.
# Usage, from anywhere:  sim/run_response_dataset.sh N [nHard] [nChunks] [nParallel]
#   N > 0 fixed number of soft events, N < 0 uniform in [1, |N|] (file response_dataset_Nmix<|N|>.root)
# Needs PP_HARD_FILE, PP_SOFT_FILE, ALICE_ML_DATA (config/env.sh) and sim/response_dataset (make -C sim response_dataset).
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f config/env.sh ]; then source config/env.sh; fi
N="$1"
NHARD="${2:-1000000}"
NCHUNK="${3:-9}"
NPAR="${4:-$NCHUNK}"  # keep NCHUNK a multiple of NPAR, or the last chunks run alone
TAG="N$N"
if [ "$N" -lt 0 ]; then TAG="Nmix${N#-}"; fi
OUT="$ALICE_ML_DATA/response_dataset"
mkdir -p "$OUT/chunks" "$OUT/logs"

STEP=$(( (NHARD + NCHUNK - 1) / NCHUNK ))
export PP_HARD_FILE PP_SOFT_FILE OUT TAG N STEP NCHUNK
# chunk index passed as $1 (BSD xargs -I limits the command to 255 bytes)
seq 0 $((NCHUNK - 1)) | xargs -P "$NPAR" -n 1 sh -c \
  'sim/response_dataset "$PP_HARD_FILE" "$PP_SOFT_FILE" "$OUT/chunks/${TAG}_of${NCHUNK}_$1.root" $N $(($1 * STEP)) $((($1 + 1) * STEP)) 1 > "$OUT/logs/${TAG}_$1.log" 2>&1' _

hadd -f -k "$OUT/response_dataset_${TAG}.root" "$OUT"/chunks/${TAG}_of${NCHUNK}_*.root > "$OUT/logs/${TAG}_hadd.log"
grep -h "^done" "$OUT"/logs/${TAG}_[0-9]*.log || true
echo "wrote $OUT/response_dataset_${TAG}.root"
