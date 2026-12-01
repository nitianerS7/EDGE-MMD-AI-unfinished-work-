# -*- coding: utf-8 -*-
"""Precompute full-song Jukebox layer-66 features.

Low-VRAM mode:
    python extract_jukebox.py --wav song.wav --out work/song_jukebox.npy --device cpu

This forces CUDA_VISIBLE_DEVICES="" before Jukebox is imported, so the ~7.7 GB
Jukebox model is loaded in CPU/system RAM and uses 0 GB of VRAM.  The output is
an (N,150,4800) float32 array that can later be fed to generate_dance.py on an
8 GB GPU.
"""
import argparse
import os
import sys
import time
import traceback

import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
for p in (PROJECT_DIR, os.path.join(PROJECT_DIR, "Motius")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def main() -> int:
    parser = argparse.ArgumentParser(description="Precompute full-song Jukebox features")
    parser.add_argument("--wav", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    args = parser.parse_args()

    wav = os.path.abspath(args.wav)
    out = os.path.abspath(args.out)
    if not os.path.isfile(wav):
        print("[jukebox] WAV not found: " + wav, flush=True)
        return 2
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    # Must happen before torch/jukemirlib import so CUDA is never initialized.
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        print("[jukebox] device: CPU (0 MB VRAM; system RAM ~7.7 GB)", flush=True)
    elif args.device == "cuda":
        print("[jukebox] device: CUDA (needs ~8 GB VRAM just for Jukebox)", flush=True)
    else:
        print("[jukebox] device: auto", flush=True)

    from motius.models.edge.audio import extract_edge_jukebox_features

    def progress(done, total):
        pct = 100.0 * done / max(1, total)
        print("[jukebox] window %d/%d (%.0f%%)" % (done, total, pct), flush=True)
        print("[jukebox] progress %d/%d" % (done, total), flush=True)

    t0 = time.time()
    print("[jukebox] reading full WAV and extracting features...", flush=True)
    try:
        features = extract_edge_jukebox_features(
            wav,
            progress_callback=progress,
        )
        np.save(out, np.asarray(features, dtype=np.float32))
        print("[jukebox] saved %s shape=%s seconds=%.1f" % (
            out, tuple(features.shape), time.time() - t0), flush=True)
        print("[jukebox] DONE", flush=True)
        return 0
    except Exception:
        print("[jukebox] FAILED", flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
