# -*- coding: utf-8 -*-
"""Precomputed Jukebox features -> EDGE sampler -> full joints.npy.

This step never loads Jukebox, so on an 8 GB GPU it only needs the EDGE model
(~0.2 GB) plus the sampler batch (~0.5 GB for a 1:48 song).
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
    parser = argparse.ArgumentParser(description="EDGE sampler from precomputed Jukebox features")
    parser.add_argument("--features", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()

    features_path = os.path.abspath(args.features)
    out = os.path.abspath(args.out)
    if not os.path.isfile(features_path):
        print("[edge] features not found: " + features_path, flush=True)
        return 2
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    features = np.load(features_path).astype(np.float32)
    if features.ndim == 2:
        features = features[None]
    if features.ndim != 3 or features.shape[1:] != (150, 4800):
        print("[edge] bad features shape %r (expected (N,150,4800))" % (features.shape,), flush=True)
        return 2
    print("[edge] features loaded shape=%s windows=%d" % (features.shape, features.shape[0]), flush=True)

    try:
        import torch
        from motius.pipelines.edge import EDGEPipeline

        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        if args.device == "cpu":
            device = "cpu"
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        print("[edge] sampler device: " + device, flush=True)
        print("[edge] loading EDGE model...", flush=True)

        pipe = EDGEPipeline.from_pretrained(os.path.join(PROJECT_DIR, "ai"), device=device)
        print("[edge] model loaded; sampling...", flush=True)

        def progress(done, total):
            print("[edge] sampling %d/%d" % (done, total), flush=True)

        t0 = time.time()
        result = pipe(music_features=features, seed=7, progress_callback=progress)
        joints = result.joints
        if hasattr(joints, "detach"):
            joints = joints.detach().cpu().numpy()
        joints = np.asarray(joints, dtype=np.float32)
        if joints.ndim != 3 or joints.shape[1:] != (24, 3):
            raise ValueError("unexpected joints shape: %r" % (joints.shape,))

        np.save(out, joints)
        print("[edge] saved %s shape=%s frames=%d seconds=%.1f" % (
            out, joints.shape, joints.shape[0], time.time() - t0), flush=True)
        print("[edge] DONE", flush=True)
        return 0
    except Exception:
        print("[edge] FAILED", flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
