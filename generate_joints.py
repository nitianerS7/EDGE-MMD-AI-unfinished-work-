# -*- coding: utf-8 -*-
"""WAV -> EDGE 24-joint joints.npy worker used by dance_gui.py.

Usage:
    python generate_joints.py --wav "input.wav" --out "work/input_joints.npy"
"""
import argparse
import os
import sys
import traceback

import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
# motius is installed editable in the venv, but keep these paths for safety.
for p in (PROJECT_DIR, os.path.join(PROJECT_DIR, "Motius")):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate EDGE joints from a WAV file")
    parser.add_argument("--wav", required=True, help="input WAV file")
    parser.add_argument("--out", required=True, help="output joints .npy")
    args = parser.parse_args()

    wav = os.path.abspath(args.wav)
    out = os.path.abspath(args.out)
    if not os.path.isfile(wav):
        print("[edge] WAV not found: " + wav, flush=True)
        return 2
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    try:
        import torch
        from motius.pipelines.edge import EDGEPipeline

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print("[edge] device: " + device, flush=True)
        print("[edge] loading model from " + os.path.join(PROJECT_DIR, "ai"), flush=True)

        pipe = EDGEPipeline.from_pretrained(os.path.join(PROJECT_DIR, "ai"), device=device)
        print("[edge] model loaded; generating...", flush=True)

        result = pipe(wav, seed=7)
        joints = result.joints
        if hasattr(joints, "detach"):
            joints = joints.detach().cpu().numpy()
        joints = np.asarray(joints, dtype=np.float32)

        if joints.ndim != 3 or joints.shape[1:] != (24, 3):
            raise ValueError("unexpected joints shape: %r (expected (T,24,3))" % (joints.shape,))

        np.save(out, joints)
        print("[edge] saved %s shape=%s frames=%d" % (out, joints.shape, joints.shape[0]), flush=True)
        print("[edge] DONE", flush=True)
        return 0
    except Exception:
        print("[edge] FAILED", flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
