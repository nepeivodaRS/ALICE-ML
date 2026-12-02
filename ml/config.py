"""Shared paths and command-line options for the ML scripts.

Path resolution, in order of priority:
  1. command-line flags (--input, --outdir)
  2. environment variables ALICE_ML_DATA and ALICE_ML_OUTPUT
  3. defaults: <repo>/pp_simulations for data, <repo>/output for results

Example:
  export ALICE_ML_DATA=/path/to/datasets
  python ml/bdt_residual.py --input ml_dataset60.root --max-entries 100000
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib

# Batch-safe backend unless the user asks for interactive windows.
if "--show" not in sys.argv:
    matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("ALICE_ML_DATA", REPO_ROOT / "pp_simulations"))
OUTPUT_DIR = Path(os.environ.get("ALICE_ML_OUTPUT", REPO_ROOT / "output"))


def make_parser(description, default_input, default_tree="t", default_outdir=None):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--input", default=default_input,
                   help="ROOT file; a bare name is looked up in $ALICE_ML_DATA "
                        f"(now {DATA_DIR})")
    p.add_argument("--tree", default=default_tree, help="TTree name")
    p.add_argument("--outdir", default=str(default_outdir or OUTPUT_DIR),
                   help="directory for plots and .npz files")
    p.add_argument("--max-entries", type=int, default=None,
                   help="read only the first N entries (quick tests)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--show", action="store_true",
                   help="open interactive plot windows")
    return p


def resolve_input(path):
    """Absolute or ./relative paths that exist are used as is, else DATA_DIR/path."""
    p = Path(path).expanduser()
    if p.is_absolute() or p.exists():
        return p
    return DATA_DIR / p


def prepare_outdir(args):
    out = Path(args.outdir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    return out


def load_tree(args, branches):
    import uproot
    path = resolve_input(args.input)
    if not path.exists():
        sys.exit(f"Input file not found: {path}  (set --input or ALICE_ML_DATA)")
    with uproot.open(path) as f:
        return f[args.tree].arrays(branches, library="np", entry_stop=args.max_entries)


def save_figure(fig, args, name):
    import matplotlib.pyplot as plt
    out = prepare_outdir(args) / f"{name}.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")
    if args.show:
        plt.show()
    plt.close(fig)
