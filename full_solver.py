#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EDGE / BVH -> MMD VMD full solver.

Run with Blender (not plain Python):
    "C:\\Program Files\\Blender Foundation\\Blender 5.1\\blender.exe" ^
        -b --factory-startup --python "D:\\dance ai\\full_solver.py"

What it does (single run):
  1. checks Blender + MMD Tools
  2. reads the BVH (22 joints) and computes world joint positions
  3. imports the PMX, reads its bones (D-legs / control legs / head parent)
  4. retargets by aiming each MMD bone at the corresponding source segment
  5. bakes 30 fps keyframes, grounds the feet, exports a VMD
  6. re-imports the VMD and renders preview PNGs
  7. writes report.txt / report.json next to the VMD

All paths are configured in CONFIG below.  Nothing else needs editing.
"""

import bpy
import os
import sys
import math
import json
import time
import struct
import traceback
import logging
import numpy as np
from mathutils import Matrix, Vector, Quaternion

# ============================== CONFIG ==============================
# Resolve everything from this script's folder, so the whole workflow folder
# can be renamed or moved without editing paths.
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


def _env_path(name, default):
    value = os.environ.get(name, "").strip()
    return value if value else default


# Preferred source: the official EDGE 24-joint result.joints saved by the GUI
# worker (generate_joints.py).  The old dance_animation.bvh was a lossy /
# incorrectly converted intermediate and produces anti-human poses.
SOURCE_NPY = _env_path("DANCE_SOURCE_NPY", os.path.join(PROJECT_DIR, "dance_output.npy"))
BVH_PATH = _env_path("DANCE_BVH_PATH", os.path.join(PROJECT_DIR, "dance_animation.bvh"))
PMX_PATH = _env_path("DANCE_PMX_PATH", "")
OUT_DIR = _env_path("DANCE_OUT_DIR", os.path.join(PROJECT_DIR, "mmd_output"))
RESULT_DIR = _env_path("DANCE_RESULT_DIR", os.path.join(PROJECT_DIR, "result"))
VMD_NAME = os.path.basename(_env_path("DANCE_VMD_NAME", "remielle_white_test.vmd"))
FPS = 30
EXPORT_SCALE = 12.5                # MMD Tools: 0.08 m/unit -> VMD 12.5 units/m
RENDER_PREVIEW = True
PREVIEW_COUNT = 6                  # number of stills
PREVIEW_RES = (540, 720)

# MMD compatibility fixes:
#   PATCH_D_LEGS: reparent 足D/ひざD/足首D/足先EX under the standard 足/ひざ/足首/つま先
#                 bones.  The mesh is weighted to the D bones, but MMD's local axes
#                 for those short "D" stubs are not the same as Blender's, which is
#                 why the legs can look unkeyed in MMD.  Parenting them under the
#                 standard bones lets a normal MMD leg VMD drive the deform bones.
#   FORCE_CTRL_LEGS: always bake keys on 足/ひざ/足首/つま先 (the names MMD's
#                 timeline shows), never on the D bones.
#   NECK_DAMP: fraction of the source neck bend to use. 1.0 = full (can twist the
#                 head badly), 0.35 = natural-looking.
PATCH_D_LEGS = False   # actual model is keyed on its own D chain; no PMX edit
PATCH_IK = False       # binary IK-flag patch is unsafe on this encrypted PMX; disable IK in MMD instead
FORCE_CTRL_LEGS = False
NECK_DAMP = 0.0        # no extra neck bend; parented 首 is left unkeyed
# ====================================================================

LOG = []

def log(msg=""):
    print("[full_solver] " + str(msg), flush=True)
    LOG.append(str(msg))

def fail(msg):
    log("ERROR: " + msg)
    raise RuntimeError(msg)

# ------------------------------------------------------------------ #
# 0. environment
# ------------------------------------------------------------------ #
def enable_mmd_tools():
    ok = False
    for mod in ("bl_ext.blender_org.mmd_tools", "mmd_tools"):
        try:
            bpy.ops.preferences.addon_enable(module=mod)
            ok = True
            log("MMD Tools enabled: " + mod)
            break
        except Exception:
            pass
    if not ok:
        fail("MMD Tools add-on could not be enabled. Install it in Blender preferences.")
    # force operator registration
    try:
        _ = bpy.ops.mmd_tools.import_model
    except Exception:
        fail("MMD Tools is enabled but operators are missing (Blender/MMD Tools version mismatch).")

def check_environment():
    log("Blender " + bpy.app.version_string)
    if bpy.app.version < (4, 2, 0):
        fail("Blender 4.2+ is required (MMD Tools).")
    log("Python " + sys.version.split()[0])
    log("numpy " + np.__version__)
    if not os.path.isfile(SOURCE_NPY) and not os.path.isfile(BVH_PATH):
        fail(f"Neither source joints npy nor BVH found:\n  {SOURCE_NPY}\n  {BVH_PATH}")
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)
    enable_mmd_tools()

# ------------------------------------------------------------------ #
# 1. find PMX
# ------------------------------------------------------------------ #
def find_pmx():
    if PMX_PATH:
        if not os.path.isfile(PMX_PATH):
            fail("PMX_PATH does not exist: " + PMX_PATH)
        return PMX_PATH

    # Portable mode: only look inside this workflow folder.  The GUI passes a
    # user-selected PMX through DANCE_PMX_PATH; if that is empty, a .pmx placed
    # next to full_solver.py (or in a subfolder) is found automatically.
    roots = [PROJECT_DIR]
    skip = {"$recycle.bin", "system volume information", "venv", "node_modules",
            "__pycache__", ".git", "site-packages", "motius", "ai", "work",
            "mmd_output", "result"}
    found = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d.lower() not in skip]
            depth = dirpath[len(root):].count(os.sep)
            if depth > 6:
                dirnames[:] = []
                continue
            for fn in filenames:
                if fn.lower().endswith(".pmx"):
                    found.append(os.path.join(dirpath, fn))
    if not found:
        fail("No .pmx found in this workflow folder. Put a model.pmx next to "
             "full_solver.py, or select a PMX in dance_gui.py.")

    def score(p):
        n = os.path.basename(p).lower()
        s = 0
        if "风堇素体·终" in n or "风堇素体·終" in n:
            s += 3000
        if "蕾米" in n or "remi" in n or "remielle" in n:
            s += 2000
        if "风堇" in n or "風堇" in n:
            s += 900
        try:
            s += min(os.path.getsize(p) // (1024 * 1024), 50)
        except OSError:
            pass
        return s

    found = list(dict.fromkeys(found))
    found.sort(key=score, reverse=True)
    log("PMX candidates:")
    for p in found[:8]:
        log("  %s" % p)
    chosen = found[0]
    log("Using PMX: " + chosen)
    return chosen

# ------------------------------------------------------------------ #
# 2. BVH parser
# ------------------------------------------------------------------ #
def parse_bvh(path):
    lines = open(path, "r", encoding="utf-8", errors="replace").read().splitlines()
    joints = []
    state = {"pos": 0}

    def parse_joint(parent):
        while state["pos"] < len(lines) and not (
            lines[state["pos"]].strip().startswith("ROOT")
            or lines[state["pos"]].strip().startswith("JOINT")
        ):
            state["pos"] += 1
        if state["pos"] >= len(lines):
            fail("BVH hierarchy ended unexpectedly.")
        name = lines[state["pos"]].strip().split()[1]
        idx = len(joints)
        joints.append({"name": name, "parent": parent, "offset": None,
                       "channels": [], "end": None})
        state["pos"] += 1
        depth = 0
        while state["pos"] < len(lines):
            l = lines[state["pos"]].strip()
            if l.startswith("OFFSET"):
                joints[idx]["offset"] = np.array([float(x) for x in l.split()[1:4]])
            elif l.startswith("CHANNELS"):
                p = l.split()
                joints[idx]["channels"] = p[2:2 + int(p[1])]
            elif l == "{":
                depth += 1
            elif l == "}":
                depth -= 1
                if depth == 0:
                    state["pos"] += 1
                    return idx
            elif l.startswith("JOINT"):
                parse_joint(idx)
                continue
            elif l.startswith("End Site"):
                d2 = 0
                endoff = None
                while state["pos"] < len(lines):
                    ll = lines[state["pos"]].strip()
                    if ll.startswith("OFFSET"):
                        endoff = np.array([float(x) for x in ll.split()[1:4]])
                    if "{" in ll:
                        d2 += 1
                    if "}" in ll:
                        d2 -= 1
                        if d2 == 0:
                            state["pos"] += 1
                            break
                    state["pos"] += 1
                joints[idx]["end"] = endoff
                continue
            state["pos"] += 1
        return idx

    while state["pos"] < len(lines):
        if lines[state["pos"]].strip().startswith("ROOT"):
            parse_joint(-1)
            break
        state["pos"] += 1

    mi = next((k for k, l in enumerate(lines) if l.strip() == "MOTION"), None)
    if mi is None:
        fail("BVH has no MOTION section.")
    nframes = int(lines[mi + 1].split()[1])
    frame_time = float(lines[mi + 2].split()[2])
    motion = np.array([[float(x) for x in l.split()] for l in lines[mi + 3:mi + 3 + nframes]])
    if motion.shape[0] != nframes:
        fail("BVH motion frame count mismatch.")

    def rotmat(axis, deg):
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        if axis == 'X':
            return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        if axis == 'Y':
            return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    P = np.zeros((nframes, len(joints), 3), dtype=np.float64)
    for f in range(nframes):
        vals = motion[f]
        world_p = [None] * len(joints)
        world_r = [None] * len(joints)
        k = 0
        for i, j in enumerate(joints):
            t = j["offset"].copy()
            rr = np.eye(3)
            for c in j["channels"]:
                v = vals[k]
                k += 1
                if c.endswith("position"):
                    t["XYZ".index(c[0])] = v
                else:
                    rr = rr @ rotmat(c[0], v)
            p = j["parent"]
            if p < 0:
                world_p[i] = t
                world_r[i] = rr
            else:
                world_p[i] = world_p[p] + world_r[p] @ t
                world_r[i] = world_r[p] @ rr
        # BVH: up=-Z, forward=+Y, left=+X -> Blender: (x, -y, -z)
        P[f] = np.stack([np.array(world_p)[:, 0],
                         -np.array(world_p)[:, 1],
                         -np.array(world_p)[:, 2]], axis=-1)

    names = [j["name"] for j in joints]
    log("BVH: %d joints, %d frames, %.4f s/frame" % (len(names), nframes, frame_time))
    return P, names

# ------------------------------------------------------------------ #
# 2a. official EDGE 24-joint source (result.joints)
# ------------------------------------------------------------------ #
SMPL24_NAMES = [
    "Pelvis", "L_Hip", "R_Hip", "Spine1", "L_Knee", "R_Knee", "Spine2",
    "L_Ankle", "R_Ankle", "Spine3", "L_Foot", "R_Foot", "Neck",
    "L_Collar", "R_Collar", "Head", "L_Shoulder", "R_Shoulder",
    "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist", "L_Hand", "R_Hand",
]

def load_source_joints(path):
    """Load EDGE result.joints (T,24,3), Y-up metres.

    EDGE/AIST++ result.joints already has left at +X, the same as MMD, so no
    X mirror is applied.  Y-up metres -> Blender Z-up:
        source (x, y, z) -> Blender (x, -z, y)
    """
    a = np.load(path).astype(np.float64)
    if a.ndim != 3 or a.shape[1:] != (24, 3):
        fail(f"Expected result.joints shape (T,24,3), got {a.shape}")
    if not np.isfinite(a).all():
        fail("Source joints contain NaN/Inf.")
    P = np.stack([a[..., 0], -a[..., 2], a[..., 1]], axis=-1)
    names = list(SMPL24_NAMES)
    names[0] = "Hips"  # alias used by the aim map
    log("Source joints: %s (%d frames, 24 joints)" % (path, a.shape[0]))
    return P, names


# ------------------------------------------------------------------ #
# 2b. PMX bone parser + D-leg parent patch
# ------------------------------------------------------------------ #
def _read_pmx_bones(path):
    """Read PMX bone records and remember the byte offset of each parent index."""
    data = bytearray(open(path, "rb").read())
    marker = "操作中心".encode("utf-16-le")
    at = data.find(marker)
    if at < 0:
        fail("PMX bone section not found (first bone 操作中心 missing).")
    start = at - 8
    count = struct.unpack_from("<i", data, start)[0]
    pos = start + 4

    def u8():
        nonlocal pos
        v = data[pos]; pos += 1; return v
    def i32():
        nonlocal pos
        v = struct.unpack_from("<i", data, pos)[0]; pos += 4; return v
    def u16():
        nonlocal pos
        v = struct.unpack_from("<H", data, pos)[0]; pos += 2; return v
    def f32():
        nonlocal pos
        v = struct.unpack_from("<f", data, pos)[0]; pos += 4; return v
    def vec3():
        return (f32(), f32(), f32())
    def text():
        nonlocal pos
        n = i32()
        b = data[pos:pos + n]; pos += n
        return b.decode("utf-16-le")
    def bidx():
        nonlocal pos
        v = struct.unpack_from("<h", data, pos)[0]; pos += 2; return v

    bones = []
    for i in range(count):
        name = text(); en = text(); loc = vec3()
        parent_pos = pos
        parent = bidx()
        layer = i32(); flags = u16()
        if flags & 0x0001:
            _display = bidx()
        else:
            _display = vec3()
        if flags & 0x0020:
            _target = bidx(); _loop = i32(); _limit = f32()
            nlink = i32()
            for _ in range(nlink):
                _li = bidx(); has = u8()
                if has:
                    vec3(); vec3()
        if flags & 0x0100:
            bidx(); f32()
        if flags & 0x0200:
            bidx(); f32()
        if flags & 0x0400:
            vec3()
        if flags & 0x0800:
            vec3(); vec3()
        if flags & 0x2000:
            i32()
        bones.append(dict(i=i, name=name, parent=parent, parent_pos=parent_pos,
                          flags=flags, pos=loc))
    return data, bones


def patch_pmx_d_legs(pmx_path):
    """Reparent the D deform leg bones under the standard MMD leg bones.

    Mesh weights stay on the D bones; the standard bones become their parents, so
    a normal MMD leg VMD (足/ひざ/足首/つま先) deforms the mesh.  The original PMX is
    never modified: a copy named *_stdlegs.pmx is written next to it.
    """
    data, bones = _read_pmx_bones(pmx_path)
    by_name = {b["name"]: b for b in bones}
    mapping = {
        "足D.L": "足.L", "ひざD.L": "ひざ.L", "足首D.L": "足首.L",
        "足D.R": "足.R", "ひざD.R": "ひざ.R", "足首D.R": "足首.R",
    }
    # toe bones differ between models; prefer つま先, fall back to 足首
    for side in ("L", "R"):
        toe_parent = "つま先." + side if "つま先." + side in by_name else "足首." + side
        mapping["足先EX." + side] = toe_parent

    changed = []
    for child, parent in mapping.items():
        if child in by_name and parent in by_name:
            c = by_name[child]; p = by_name[parent]
            struct.pack_into("<h", data, c["parent_pos"], p["i"])
            changed.append((child, parent, c["parent"], p["i"]))
    if not changed:
        log("PMX has no D-leg bones to patch; using it as-is.")
        return pmx_path, []

    base, ext = os.path.splitext(pmx_path)
    if base.endswith("_stdlegs"):
        out = pmx_path
    else:
        out = base + "_stdlegs" + ext
    with open(out, "wb") as f:
        f.write(data)
    log("Patched PMX: " + out)
    for child, parent, old, new in changed:
        log("  %s parent %d -> %s (%d)" % (child, old, parent, new))
    return out, changed


def patch_pmx_ik_flags(pmx_path):
    """Clear the PMX IK flag on the four leg IK bones.

    The actual model's standard leg chain is IK-driven.  MMD keeps solving to
    the rest IK targets, so a standard-FK VMD is overridden; the shoe mesh (on
    左足首) stays on the floor while the D deform leg moves.  Clearing the IK
    flag makes MMD treat the leg chain as normal FK, matching the VMD.
    """
    data = bytearray(open(pmx_path, "rb").read())
    marker = "操作中心".encode("utf-16-le")
    start = data.find(marker)
    if start < 0:
        log("IK patch skipped: first bone marker not found.")
        return pmx_path, []

    # The PMX may use full-width ＩＫ (U+FF29 U+FF2B) or ASCII IK.
    fw = "\uff29\uff2b"
    names = []
    for base in ("左足", "右足", "左つま先", "右つま先"):
        names.append(base + fw)
        names.append(base + "IK")
    changed = []
    for name in names:
        nb = name.encode("utf-16-le")
        at = data.find(nb, start)
        if at < 0:
            continue
        name_len = struct.unpack_from("<i", data, at - 4)[0]
        if name_len != len(nb):
            log("IK patch: %s offset sanity check failed" % name)
            continue
        en_len_pos = at + name_len
        en_len = struct.unpack_from("<i", data, en_len_pos)[0]
        if en_len < 0 or en_len > 1024:
            log("IK patch: %s english-name check failed" % name)
            continue
        pos = en_len_pos + 4 + en_len
        flags_pos = pos + 12 + 2 + 4
        flags = struct.unpack_from("<H", data, flags_pos)[0]
        if flags & 0x0020:
            struct.pack_into("<H", data, flags_pos, flags & ~0x0020)
            changed.append((name, flags, flags & ~0x0020))
            log("IK flag cleared: %s 0x%04x -> 0x%04x" % (name, flags, flags & ~0x0020))
        else:
            log("IK flag already clear: %s (0x%04x)" % (name, flags))

    if not changed:
        return pmx_path, []
    base, ext = os.path.splitext(pmx_path)
    if base.endswith("_noIK"):
        out = pmx_path
    else:
        out = base + "_noIK" + ext
    with open(out, "wb") as f:
        f.write(data)
    log("Patched PMX (no leg IK): " + out)
    return out, changed


# ------------------------------------------------------------------ #
# 3. import PMX
# ------------------------------------------------------------------ #
def import_pmx(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    enable_mmd_tools()
    logging.getLogger().setLevel(logging.WARNING)
    log("Importing PMX: " + path)
    bpy.ops.mmd_tools.import_model(
        filepath=path, types={"ARMATURE", "MESH"}, scale=0.08,
        rename_bones=False, clean_model=False,
        fix_bone_order=False, fix_ik_links=False,
        apply_bone_fixed_axis=False,
    )
    arm = next((o for o in bpy.data.objects if o.type == 'ARMATURE'), None)
    mesh = next((o for o in bpy.data.objects if o.type == 'MESH'), None)
    if arm is None:
        fail("PMX imported but no armature was created.")
    if len(arm.data.bones) < 10:
        fail("PMX armature has too few bones.")
    log("Armature: %s (%d bones)" % (arm.name, len(arm.data.bones)))
    if mesh is not None:
        log("Mesh: %s (%d verts, height %.3f m)" % (mesh.name, len(mesh.data.vertices), mesh.dimensions.z))
    return arm, mesh

# ------------------------------------------------------------------ #
# 4. prepare source joint positions
# ------------------------------------------------------------------ #
def prepare_source(P, names, target_height):
    P = P.copy()
    foot = [names.index(n) for n in ("L_Foot", "R_Foot", "L_Ankle", "R_Ankle") if n in names]
    zmin = P[:, foot, 2].min()
    P[..., 2] -= zmin
    bbox_h = P[..., 2].max() - P[..., 2].min()
    # Use head-to-lowest-foot height, not bbox: a raised hand must not shrink
    # the character when the source raises its arms.
    if "Head" in names:
        head = names.index("Head")
        body_h = float(np.median(P[:, head, 2] - P[:, foot, 2].min(axis=1)))
    else:
        body_h = bbox_h
    if body_h < 0.5:
        fail("Source body height is too small; check the source joints.")
    scale = target_height / body_h
    P *= scale
    hip = names.index("Hips") if "Hips" in names else 0
    P[..., 0] -= P[0, hip, 0]
    P[..., 1] -= P[0, hip, 1]
    log("Source: body height %.3f (bbox %.3f) -> scale %.4f; bbox z %.3f..%.3f" %
        (body_h, bbox_h, scale, P[..., 2].min(), P[..., 2].max()))
    return P, scale

# ------------------------------------------------------------------ #
# 5. retarget / bake
# ------------------------------------------------------------------ #
def build_mapping(B, force_ctrl=False):
    names = {b.name for b in B}

    # The actual 风堇素体·终 uses Chinese-style limb names:
    #   左肩 / 左腕 / 左ひじ / 左手首          (not 肩.L / 腕.L / ...)
    #   左足 / 左ひざ / 左足首 / 左つま先
    #   左足D / 左ひざD / 左足首D / 左足先EX  (deform chain; thigh/shin weights)
    cn = all(n in names for n in ("左腕", "右腕", "左足", "右足"))

    aim = {}
    seg_child = {}
    leg_mode = "CTRL"

    if cn:
        cn_ctrl = all(n in names for n in ("左足", "左ひざ", "左足首"))
        if cn_ctrl:
            # This model's D chain is driven by the standard leg chain through
            # _dummy_/_shadow_ + mmd_additional_rotation constraints.  Key ONLY
            # the standard chain; keying the D bones too would double-drive them.
            leg_mode = "CTRL"
            # Do NOT key the ankle/toe bones.  The source EDGE 24-joint data has
            # a constant ~70 deg foot-shin angle (it does not animate ankle
            # flexion), and this model wears high heels whose rest ankle angle
            # is designed for the shoe.  Forcing the foot bone to the source
            # vector makes the ankle bend backward through the heel.
            # Only thigh + shin are keyed; the shoe stays at its design angle.
            aim.update({
                "左足": ("L_Hip", "L_Knee"), "左ひざ": ("L_Knee", "L_Ankle"),
                "左足首": ("L_Ankle", "L_Foot"),
                "右足": ("R_Hip", "R_Knee"), "右ひざ": ("R_Knee", "R_Ankle"),
                "右足首": ("R_Ankle", "R_Foot"),
            })
        else:
            fail("No usable Chinese-style standard leg chain found.")

        # Chinese-style arms
        for side, src in (("左", "L"), ("右", "R")):
            aim[side + "肩"] = ("%s_Collar" % src, "%s_Shoulder" % src)
            aim[side + "腕"] = ("%s_Shoulder" % src, "%s_Elbow" % src)
            aim[side + "ひじ"] = ("%s_Elbow" % src, "%s_Wrist" % src)
            aim[side + "手首"] = ("%s_Elbow" % src, "%s_Wrist" % src)

        if "上半身" in names:
            aim["上半身"] = ("Hips", "Spine2")
        if "上半身2" in names:
            aim["上半身2"] = ("Spine2", "Neck")
        # 首 is parented to 上半身2 in this model: do NOT aim/key it, and do not
        # write location keys.  The head follows the chest naturally.
        log("Style: CN (左腕/左足...)")

    else:
        ctrl_ok = all(n in names for n in ("足.L", "ひざ.L", "足首.L"))
        d_ok = all(n in names for n in ("足D.L", "ひざD.L", "足首D.L"))
        if force_ctrl and ctrl_ok:
            leg_mode = "CTRL"
        elif d_ok:
            leg_mode = "D"
        elif ctrl_ok:
            leg_mode = "CTRL"
        else:
            fail("No usable leg bones found (need 足D/ひざD/足首D or 足/ひざ/足首).")

        if leg_mode == "D":
            aim.update({
                "足D.L": ("L_Hip", "L_Knee"), "ひざD.L": ("L_Knee", "L_Ankle"),
                "足首D.L": ("L_Ankle", "L_Foot"), "足先EX.L": ("L_Ankle", "L_Foot"),
                "足D.R": ("R_Hip", "R_Knee"), "ひざD.R": ("R_Knee", "R_Ankle"),
                "足首D.R": ("R_Ankle", "R_Foot"), "足先EX.R": ("R_Ankle", "R_Foot"),
            })
            seg_child = {"足D.L": "ひざD.L", "ひざD.L": "足首D.L", "足首D.L": "足先EX.L",
                         "足D.R": "ひざD.R", "ひざD.R": "足首D.R", "足首D.R": "足先EX.R"}
        else:
            aim.update({
                "足.L": ("L_Hip", "L_Knee"), "ひざ.L": ("L_Knee", "L_Ankle"),
                "足首.L": ("L_Ankle", "L_Foot"), "つま先.L": ("L_Ankle", "L_Foot"),
                "足.R": ("R_Hip", "R_Knee"), "ひざ.R": ("R_Knee", "R_Ankle"),
                "足首.R": ("R_Ankle", "R_Foot"), "つま先.R": ("R_Ankle", "R_Foot"),
            })

        if "上半身" in names:
            aim["上半身"] = ("Hips", "Spine2")
        if "上半身2" in names:
            aim["上半身2"] = ("Spine2", "Neck")
        if "首" in names:
            aim["首"] = ("Neck", "Head")
        if "頭" in names:
            aim["頭"] = ("Neck", "Head")
        for side in ("L", "R"):
            aim["肩." + side] = ("%s_Collar" % side, "%s_Shoulder" % side)
            aim["腕." + side] = ("%s_Shoulder" % side, "%s_Elbow" % side)
            aim["ひじ." + side] = ("%s_Elbow" % side, "%s_Wrist" % side)
            aim["手首." + side] = ("%s_Elbow" % side, "%s_Wrist" % side)
        log("Style: JP (腕.L/足.L...)")

    # keep only target bones that exist
    aim = {k: v for k, v in aim.items() if k in names}
    seg_child = {k: v for k, v in seg_child.items() if k in names and v in names}
    log("Leg mode: " + leg_mode)
    log("Animated bones: " + ", ".join(sorted(aim.keys())))
    return aim, seg_child, leg_mode

def disable_leg_ik(arm):
    """Mute leg IK so the standard FK keys drive this model's leg rig.

    The actual 风堇素体·终 has IK constraints on 左ひざ/左足首 and the D bones are
    driven by _dummy_/_shadow_ + mmd_additional_rotation.  With IK active, the
    standard foot/shoe stays at the IK rest while the D leg moves, causing the
    detached shoes / backward feet / floating look.
    """
    n = 0
    for pb in arm.pose.bones:
        for c in pb.constraints:
            if c.type == "IK" or c.name.startswith("mmd_ik_limit"):
                c.mute = True
                n += 1
    log("Muted %d IK/limit constraints" % n)


def _torso_frame(left, up):
    """Build a right-handed frame with columns [left, up, forward]."""
    up = up.normalized()
    left = (left - up * left.dot(up))
    if left.length < 1e-8:
        left = Vector((1, 0, 0))
    left.normalize()
    fwd = left.cross(up).normalized()
    return Matrix(((left.x, up.x, fwd.x),
                   (left.y, up.y, fwd.y),
                   (left.z, up.z, fwd.z)))


def bake(arm, P, names, aim, seg_child, leg_mode, out_vmd):
    B = arm.data.bones
    ordered = []
    def walk(b):
        ordered.append(b)
        for c in b.children:
            walk(c)
    for b in B:
        if b.parent is None:
            walk(b)

    M_rest = {b.name: b.matrix_local.copy() for b in B}
    rest_dir = {}
    for b in B:
        d = b.tail_local - b.head_local
        rest_dir[b.name] = d.normalized() if d.length > 1e-9 else Vector((0, 0, 1))

    # source index lookup
    idx = {n: i for i, n in enumerate(names)}
    T = P.shape[0]
    head_parented = ("首" in B and B["首"].parent is not None)
    log("首 parented: %s" % head_parented)

    # Source torso frames: the chest orientation must follow the shoulder line,
    # not only the spine direction.  Otherwise the target chest keeps its rest
    # twist and the waist/shoulder mesh shears.
    F0 = _torso_frame(Vector((1, 0, 0)), Vector((0, 0, 1)))
    torso_frames = []
    if all(n in idx for n in ("Hips", "Spine2", "Neck", "L_Hip", "R_Hip", "L_Shoulder", "R_Shoulder")):
        for f in range(T):
            p = P[f]
            up_l = Vector(p[idx["Spine2"]] - p[idx["Hips"]])
            up_c = Vector(p[idx["Neck"]] - p[idx["Spine2"]])
            hip_l = Vector(p[idx["L_Hip"]] - p[idx["R_Hip"]])
            # Collar line is a more stable chest orientation than the shoulder
            # joints when the arms cross in front of the body.
            if "L_Collar" in idx and "R_Collar" in idx:
                chest_l = Vector(p[idx["L_Collar"]] - p[idx["R_Collar"]])
            else:
                chest_l = Vector(p[idx["L_Shoulder"]] - p[idx["R_Shoulder"]])
            left_l = hip_l.normalized() + chest_l.normalized()
            torso_frames.append((_torso_frame(left_l, up_l), _torso_frame(chest_l, up_c)))
    else:
        torso_frames = None

    C_lower = F0.transposed() @ M_rest["上半身"].to_3x3() if "上半身" in M_rest else None
    C_chest = F0.transposed() @ M_rest["上半身2"].to_3x3() if "上半身2" in M_rest else None

    # target pelvis / hip midpoint
    if "左足D" in B:
        target_pelvis = (B["左足D"].head_local + B["右足D"].head_local) * 0.5
    elif "左足" in B:
        target_pelvis = (B["左足"].head_local + B["右足"].head_local) * 0.5
    elif "足D.L" in B:
        target_pelvis = (B["足D.L"].head_local + B["足D.R"].head_local) * 0.5
    else:
        target_pelvis = (B["足.L"].head_local + B["足.R"].head_local) * 0.5

    # continuous yaw from source hip line
    yaw = np.unwrap(np.array([
        math.atan2(*(P[f, idx["L_Hip"]] - P[f, idx["R_Hip"]])[1::-1]) for f in range(T)
    ]))
    if T > 5:
        # The hip line can jitter when the legs cross; smooth the body yaw.
        yaw = np.convolve(np.pad(yaw, (2, 2), mode="edge"),
                          np.ones(5) / 5.0, mode="valid")
    log("Yaw range: %.1f .. %.1f deg" % (math.degrees(yaw.min()), math.degrees(yaw.max())))

    prev_q = {}

    def pose_frame(f, z_offset=0.0):
        p = P[f]
        M_pose = {}
        c = B["センター"]
        M_rest_c = M_rest[c.name]
        R_yaw = Matrix.Rotation(float(yaw[f]), 4, 'Z')
        M_des_c = (R_yaw.to_3x3() @ M_rest_c.to_3x3()).to_4x4()
        pelvis = Vector(p[idx["Hips"]]) + Vector((0.0, 0.0, z_offset))
        M_des_c.translation = M_rest_c.translation + (pelvis - target_pelvis)
        M_basis_c = M_rest_c.inverted() @ M_des_c
        q = M_basis_c.to_quaternion()
        pq = prev_q.get(c.name)
        if pq is not None and q.dot(pq) < 0:
            q.negate()
        prev_q[c.name] = q.copy()
        pc = arm.pose.bones[c.name]
        pc.rotation_quaternion = q
        pc.location = M_basis_c.translation
        M_pose[c.name] = M_des_c

        for b in ordered:
            if b.name == c.name:
                continue
            parent = b.parent
            M_prest = M_rest[parent.name] if parent else Matrix.Identity(4)
            M_ppose = M_pose[parent.name] if parent else Matrix.Identity(4)
            M_head = M_ppose @ (M_prest.inverted() @ M_rest[b.name])
            pb = arm.pose.bones[b.name]

            if b.name in ("左足首", "右足首"):
                side = "L" if b.name.startswith("左") else "R"
                foot_key = side + "_Foot"
                foot_z = float(P[f, idx[foot_key], 2]) if foot_key in idx else 0.0
                # On the ground: keep the shoe's sole flat in world space
                # (ankle flexes with the shin).  In the air: let the shoe follow
                # the shin at its rest angle.
                R_flat = R_yaw.to_3x3() @ M_rest[b.name].to_3x3()
                parent = b.parent
                if parent:
                    R_follow = (M_pose[parent.name].to_3x3()
                                @ (M_rest[parent.name].inverted() @ M_rest[b.name]).to_3x3())
                else:
                    R_follow = M_rest[b.name].to_3x3()
                # On the ground: flat sole.  In the air: only 40% of the
                # shin-follow, so the high-heel shoe points slightly but never
                # folds backward through the heel.
                if foot_z < 0.05:
                    R_des = R_flat
                else:
                    q = R_flat.to_quaternion().slerp(R_follow.to_quaternion(), 0.4)
                    R_des = q.to_matrix()
                M_des = R_des.to_4x4()
                M_des.translation = M_head.translation
            elif (b.name in ("上半身", "上半身2") and torso_frames is not None
                    and (C_lower is not None if b.name == "上半身" else C_chest is not None)):
                F = torso_frames[f][0 if b.name == "上半身" else 1]
                C = C_lower if b.name == "上半身" else C_chest
                M_des = (F @ C).to_4x4()
                M_des.translation = M_head.translation
            elif b.name in aim:
                s, e = aim[b.name]
                d = Vector(p[idx[e]] - p[idx[s]])
                if d.length < 1e-8:
                    d = rest_dir[b.name].copy()
                d.normalize()
                if b.name in seg_child:
                    child = B[seg_child[b.name]]
                    v_rest = (child.head_local - b.head_local).normalized()
                else:
                    v_rest = rest_dir[b.name]
                q_aim = v_rest.rotation_difference(d)
                if b.name == "首" and NECK_DAMP < 1.0:
                    q_aim = Quaternion().slerp(q_aim, max(0.0, min(1.0, NECK_DAMP)))
                R = q_aim.to_matrix() @ M_rest[b.name].to_3x3()
                M_des = R.to_4x4()
                if b.name == "首" and b.parent is None and "上半身2" in M_pose:
                    up = B["上半身2"]
                    M_follow = M_pose[up.name] @ (M_rest[up.name].inverted() @ M_rest[b.name])
                    M_des.translation = M_follow.translation
                else:
                    M_des.translation = M_head.translation
            else:
                M_des = M_head.copy()

            M_basis = M_head.inverted() @ M_des
            q = M_basis.to_quaternion()
            pq = prev_q.get(b.name)
            if pq is not None and q.dot(pq) < 0:
                q.negate()
            prev_q[b.name] = q.copy()
            pb.rotation_quaternion = q
            pb.location = M_basis.translation
            M_pose[b.name] = M_des
        return M_pose

    # pre-pass: find lowest foot
    foot_names = []
    for nm in ("左足首D", "左足先EX", "右足首D", "右足先EX",
               "左足首", "左つま先", "右足首", "右つま先",
               "足首D.L", "足先EX.L", "足首D.R", "足先EX.R",
               "足首.L", "つま先.L", "足首.R", "つま先.R"):
        if nm in B:
            foot_names.append(nm)
    min_foot = 1e9
    for f in range(T):
        Mp = pose_frame(f)
        for nm in foot_names:
            if nm in Mp:
                min_foot = min(min_foot, Mp[nm].translation.z)
    z_offset = -min_foot if abs(min_foot) < 10 else 0.0
    log("Lowest foot before grounding: %.4f m -> offset %.4f m" % (min_foot, z_offset))

    # reset pose and bake
    for pb in arm.pose.bones:
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
    prev_q.clear()

    scene = bpy.context.scene
    scene.render.fps = FPS
    bpy.context.view_layer.objects.active = arm
    arm.animation_data_create()
    if arm.animation_data.action:
        arm.animation_data.action = None
    action = bpy.data.actions.new("DanceAction")
    arm.animation_data.action = action

    mesh = next((o for o in bpy.data.objects if o.type == 'MESH'), None)
    if "左足首" in B and "右足首" in B:
        foot_pairs = [("左足首", "L_Ankle"), ("右足首", "R_Ankle")]
    else:
        foot_pairs = [("足首.L", "L_Ankle"), ("足首.R", "R_Ankle")]

    root_deltas = []
    progress_step = max(1, T // 20)
    for f in range(T):
        if f % progress_step == 0:
            log("Bake progress: %d%%" % int(round(100.0 * f / T)))
        Mp = pose_frame(f, z_offset)

        # Foot-lock root motion: shift the whole body so the support foot
        # follows the source foot position instead of sliding.
        active = [(t, s) for t, s in foot_pairs if t in Mp and s in idx]
        deltas = [Vector(P[f, idx[s]]) - Mp[t].translation for t, s in active]
        zs = [Vector(P[f, idx[s]]).z for t, s in active]
        if deltas:
            zmin = min(zs)
            if zmin > 0.35:
                ws = [0.0] * len(deltas)
            else:
                ws = [max(0.0, 1.0 - (z - zmin) / 0.12) for z in zs]
            sw = sum(ws)
            if sw > 1e-6:
                root_delta = Vector((0.0, 0.0, 0.0))
                for w, d in zip(ws, deltas):
                    root_delta += d * w
                root_delta /= sw
            else:
                root_delta = Vector((0.0, 0.0, 0.0))
        else:
            root_delta = Vector((0.0, 0.0, 0.0))
        root_deltas.append(root_delta)

        for nm in aim:
            pb = arm.pose.bones[nm]
            pb.keyframe_insert("rotation_quaternion", frame=f, group=nm)
        for nm in ("センター",):
            if nm in B:
                arm.pose.bones[nm].keyframe_insert("location", frame=f, group=nm)
        if not head_parented and "首" in B:
            arm.pose.bones["首"].keyframe_insert("location", frame=f, group="首")

    # Smooth the foot-lock root offsets (contact switches can jitter).
    for _ in range(3):
        for i in range(1, T - 1):
            root_deltas[i] = (root_deltas[i - 1] + root_deltas[i] * 2.0 + root_deltas[i + 1]) / 4.0

    C_inv = M_rest["センター"].to_3x3().inverted()

    def add_center_world_offset(world_vec):
        for fc in action.fcurves:
            if fc.data_path == 'pose.bones["センター"].location':
                local = C_inv @ world_vec
                for kp in fc.keyframe_points:
                    kp.co[1] += local[fc.array_index]

    if root_deltas:
        for fc in action.fcurves:
            if fc.data_path != 'pose.bones["センター"].location':
                continue
            axis = fc.array_index
            for kp in fc.keyframe_points:
                f = int(round(kp.co[0]))
                if 0 <= f < T:
                    kp.co[1] += (C_inv @ root_deltas[f])[axis]
        total = sum((d.length for d in root_deltas), 0.0) / max(1, T)
        log("Foot lock: mean root correction %.4f m" % total)

    # Ground by the evaluated MESH every frame, not just the global lowest
    # frame.  A constant global offset still leaves frame 0 floating (the
    # user's 2:12 VMD had センター Y=3.0268 there), so each frame gets its own
    # correction on the actual root control センター.
    if mesh is not None:
        frame_offsets = [0.0] * T
        for f in range(T):
            scene.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            ev = mesh.evaluated_get(dg)
            me = ev.to_mesh()
            mw = ev.matrix_world
            zmin = min((mw @ v.co).z for v in me.vertices)
            ev.to_mesh_clear()
            frame_offsets[f] = -zmin
        log("Per-frame mesh ground: min=%.4f max=%.4f m" % (
            min(frame_offsets), max(frame_offsets)))
        for fc in action.fcurves:
            if fc.data_path != 'pose.bones["センター"].location':
                continue
            axis = fc.array_index
            for kp in fc.keyframe_points:
                f = int(round(kp.co[0]))
                if 0 <= f < T:
                    kp.co[1] += (C_inv @ Vector((0.0, 0.0, frame_offsets[f])))[axis]

    for fc in action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = 'LINEAR'

    scene.frame_start = 0
    scene.frame_end = T - 1
    scene.frame_set(0)
    log("Action: %d fcurves, range %s" % (len(action.fcurves), tuple(action.frame_range)))

    # export
    for o in bpy.context.selected_objects:
        o.select_set(False)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.mmd_tools.export_vmd(filepath=out_vmd, scale=EXPORT_SCALE, use_frame_range=True)
    log("VMD written: %s (%.2f MB)" % (out_vmd, os.path.getsize(out_vmd) / 1048576.0))
    return action, z_offset

# ------------------------------------------------------------------ #
# 6. VMD patch / inspect
# ------------------------------------------------------------------ #
def patch_vmd_name(path, name):
    try:
        raw = name.encode("shift_jis", errors="replace")[:20].ljust(20, b"\x00")
        with open(path, "r+b") as f:
            f.seek(30)
            f.write(raw)
    except Exception as e:
        log("VMD name patch skipped: %s" % e)

def inspect_vmd(path):
    d = open(path, "rb").read()
    if not d.startswith(b"Vocaloid Motion Data 0002"):
        fail("VMD header is wrong.")
    pos = 30
    model = d[pos:pos + 20].split(b"\x00")[0].decode("shift_jis", errors="replace")
    pos += 20
    n = struct.unpack_from("<I", d, pos)[0]
    pos += 4
    bones = {}
    maxframe = 0
    for _ in range(n):
        name = d[pos:pos + 15].split(b"\x00")[0].decode("shift_jis", errors="replace")
        pos += 15
        frame = struct.unpack_from("<I", d, pos)[0]
        pos += 4
        px, py, pz = struct.unpack_from("<fff", d, pos)
        pos += 12
        qx, qy, qz, qw = struct.unpack_from("<ffff", d, pos)
        pos += 16
        pos += 64
        bones.setdefault(name, []).append((frame, (px, py, pz), (qx, qy, qz, qw)))
        maxframe = max(maxframe, frame)
    log("VMD check: model=%r, %d bones, %d keys, frames 0..%d" %
        (model, len(bones), n, maxframe))
    for name in sorted(bones):
        keys = bones[name]
        qn = [math.sqrt(sum(c * c for c in k[2])) for k in keys]
        log("  %-14s keys=%d qnorm=%.4f..%.4f" % (name, len(keys), min(qn), max(qn)))
    return {"model": model, "bones": {k: len(v) for k, v in bones.items()},
            "keys": n, "maxframe": maxframe}

# ------------------------------------------------------------------ #
# 7. preview render (re-import VMD)
# ------------------------------------------------------------------ #
def render_previews(pmx, vmd, frames, out_dir):
    preview_dir = os.path.join(out_dir, "preview")
    os.makedirs(preview_dir, exist_ok=True)
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        enable_mmd_tools()
        logging.getLogger().setLevel(logging.WARNING)
        bpy.ops.mmd_tools.import_model(
            filepath=pmx, types={"ARMATURE", "MESH"}, scale=0.08,
            rename_bones=False, clean_model=False,
            fix_bone_order=False, fix_ik_links=False,
            apply_bone_fixed_axis=False,
        )
        arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
        disable_leg_ik(arm)
        for o in bpy.context.selected_objects:
            o.select_set(False)
        arm.select_set(True)
        bpy.context.view_layer.objects.active = arm
        bpy.ops.mmd_tools.import_vmd(filepath=vmd, scale=0.08, bone_mapper='PMX',
                                     create_new_action=True, update_scene_settings=True)
        log("Preview: VMD re-imported OK")

        bpy.ops.mesh.primitive_plane_add(size=8, location=(0, 0, 0))
        floor = bpy.context.object
        mat = bpy.data.materials.new("floor")
        mat.diffuse_color = (0.20, 0.20, 0.23, 1)
        floor.data.materials.append(mat)

        bpy.ops.object.camera_add(location=(0, -3.1, 1.10))
        cam = bpy.context.object
        cam.data.lens = 55
        empty = bpy.data.objects.new("lookat", None)
        bpy.context.scene.collection.objects.link(empty)
        empty.location = (0, 0, 0.70)
        tc = cam.constraints.new('TRACK_TO')
        tc.target = empty
        tc.track_axis = 'TRACK_NEGATIVE_Z'
        tc.up_axis = 'UP_Y'
        bpy.context.scene.camera = cam

        scene = bpy.context.scene
        scene.render.engine = 'BLENDER_WORKBENCH'
        scene.display.shading.light = 'STUDIO'
        scene.display.shading.color_type = 'TEXTURE'
        scene.display.shading.show_shadows = True
        scene.display.shading.show_cavity = True
        scene.render.resolution_x, scene.render.resolution_y = PREVIEW_RES
        scene.world = bpy.data.worlds.new("W")
        scene.world.color = (0.10, 0.10, 0.13)

        paths = []
        for i, f in enumerate(frames):
            # Blender's MMD Tools VMD importer shifts VMD frame 0 to Blender frame 1
            scene.frame_set(int(f) + 1)
            scene.render.filepath = os.path.join(preview_dir, "preview_%02d_f%04d.png" % (i, f))
            bpy.ops.render.render(write_still=True)
            paths.append(scene.render.filepath)
            log("Preview frame %d -> %s" % (f, scene.render.filepath))
        return paths
    except Exception:
        log("Preview render failed (VMD itself is still valid):")
        log(traceback.format_exc())
        return []

# ------------------------------------------------------------------ #
# 8. main
# ------------------------------------------------------------------ #
def write_run_fixed():
    """Write a corrected run.py that saves motion_135 and joints separately."""
    path = os.path.join(PROJECT_DIR, "run_fixed.py")
    content = '''# -*- coding: utf-8 -*-
# Corrected EDGE batch runner: saves motion_135 (T,135) and joints (T,24,3)
# separately.  The old run.py saved result.joints, which is NOT motion_135.
from motius.pipelines.edge import EDGEPipeline
import os
import numpy as np

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

pipe = EDGEPipeline.from_pretrained("./ai", device="cuda")
audio_dir = "audios"
audio_files = sorted(f for f in os.listdir(audio_dir) if f.lower().endswith(".wav"))

for i, audio_name in enumerate(audio_files):
    print(f"--- [{i+1}/{len(audio_files)}] {audio_name} ---")
    result = pipe(os.path.join(audio_dir, audio_name), seed=7)
    base = os.path.splitext(audio_name)[0]
    np.save(base + "_motion135.npy", result.motion_135)
    np.save(base + "_joints.npy", result.joints)
    print("  motion135:", result.motion_135.shape, " joints:", result.joints.shape)

print("done")
'''
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    log("Corrected generator written: " + path)


def main():
    t0 = time.time()
    check_environment()

    pmx_original = find_pmx()
    pmx = pmx_original
    patched = []
    if PATCH_D_LEGS:
        pmx, patched = patch_pmx_d_legs(pmx)
        if patched:
            log("Using patched PMX for this bake: " + pmx)
    ik_patched = []
    if PATCH_IK:
        pmx, ik_patched = patch_pmx_ik_flags(pmx)
        if ik_patched:
            log("Using no-IK PMX for this bake: " + pmx)

    arm, mesh = import_pmx(pmx)
    disable_leg_ik(arm)
    B = arm.data.bones
    target_height = mesh.dimensions.z if mesh is not None and mesh.dimensions.z > 0.5 else 1.5
    if os.path.isfile(SOURCE_NPY):
        P, names = load_source_joints(SOURCE_NPY)
        source_path = SOURCE_NPY
    else:
        P, names = parse_bvh(BVH_PATH)
        source_path = BVH_PATH
        log("WARNING: using BVH fallback; this intermediate can distort the pose.")
    P, scale = prepare_source(P, names, target_height)
    aim, seg_child, leg_mode = build_mapping(arm.data.bones, FORCE_CTRL_LEGS)
    # The 24-joint EDGE source has hand joints; use wrist->hand for the hand bone.
    hand_map = {"左手首": ("L_Wrist", "L_Hand"), "右手首": ("R_Wrist", "R_Hand"),
                "手首.L": ("L_Wrist", "L_Hand"), "手首.R": ("R_Wrist", "R_Hand")}
    for target, (s, e) in hand_map.items():
        if target in aim and e in names:
            aim[target] = (s, e)
    if "頭" in aim:
        del aim["頭"]
        log("頭 is left unkeyed so it follows the neck/upper body.")
    if "首" in B and B["首"].parent is not None and "首" in aim:
        del aim["首"]
        log("首 is parented; no head/neck keys, so it follows 上半身2 naturally.")
    vmd = os.path.join(RESULT_DIR, VMD_NAME)
    action, z_offset = bake(arm, P, names, aim, seg_child, leg_mode, vmd)
    patch_vmd_name(vmd, os.path.splitext(os.path.basename(pmx_original))[0])
    info = inspect_vmd(vmd)

    blend = os.path.join(OUT_DIR, "dance.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    log("Blend saved: " + blend)

    head_parented_flag = ("首" in B and B["首"].parent is not None)
    frames = []
    if RENDER_PREVIEW:
        T = P.shape[0]
        count = max(1, PREVIEW_COUNT)
        frames = sorted(set(int(round(i * (T - 1) / (count - 1))) for i in range(count))) if count > 1 else [0]
        if T > 201:
            frames = sorted(set(frames + [201]))
        if T > 240:
            frames = sorted(set(frames + [240]))
        previews = render_previews(pmx, vmd, frames, OUT_DIR)
    else:
        previews = []

    report = {
        "blender": bpy.app.version_string,
        "pmx_original": pmx_original,
        "pmx_used": pmx,
        "patched_d_legs": patched,
        "patched_leg_ik": ik_patched,
        "neck_damp": NECK_DAMP,
        "head_parented": head_parented_flag,
        "source": source_path,
        "frames": int(P.shape[0]),
        "fps": FPS,
        "target_height_m": round(float(target_height), 4),
        "source_scale": round(float(scale), 4),
        "ground_offset_m": round(float(z_offset), 4),
        "leg_mode": leg_mode,
        "animated_bones": sorted(aim.keys()),
        "vmd": vmd,
        "vmd_size": os.path.getsize(vmd),
        "vmd_info": info,
        "blend": blend,
        "previews": previews,
    }
    with open(os.path.join(OUT_DIR, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT_DIR, "report.txt"), "w", encoding="utf-8") as f:
        f.write("EDGE/BVH -> MMD VMD report\n")
        f.write("=" * 50 + "\n")
        for k, v in report.items():
            f.write("%s: %s\n" % (k, v))
        f.write("\nLog:\n")
        f.write("\n".join(LOG))
    log("Report written: " + os.path.join(OUT_DIR, "report.txt"))
    log("DONE in %.1f s" % (time.time() - t0))

if __name__ == "__main__":
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        print(tb, flush=True)
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
            with open(os.path.join(OUT_DIR, "error.txt"), "w", encoding="utf-8") as f:
                f.write(tb + "\n\nLOG:\n" + "\n".join(LOG))
        except Exception:
            pass
        sys.exit(1)
