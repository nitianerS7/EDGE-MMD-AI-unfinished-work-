#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EDGE SMPL-24 -> MMD retarget (merged into the application as full_solver.py).

Normal GUI / pipeline use needs no command-line arguments: dance_gui.py starts
Blender with this script and passes the paths through DANCE_* environment variables:

  DANCE_SOURCE_NPY, DANCE_PMX_PATH, DANCE_VMD_NAME, DANCE_RESULT_DIR

The only file this script writes is the VMD.  It does not save a .blend, report,
preview images or any other sidecar output.

Standalone use is also possible:

  "C:\\Program Files\\Blender Foundation\\Blender 5.1\\blender.exe" ^
      -b --factory-startup --python "D:\\EDGE dance ai 1.01\\full_solver.py" -- ^
      --joints "D:\\EDGE dance ai 1.01\\dance_output.npy" ^
      --pmx "G:\\整活儿\\3D\\模型\\崩铁素体MMD（Girl体型）\\崩铁素体去首(Girl体型).pmx"

What this version does:
- source joints are (T, 24, 3) EDGE/AIST++ joints, Y-up metres (the .npy written by
  generate_dance.py); they are converted to Blender Z-up (x, -z, y);
- target is a PMX, imported at scale 0.08 with MMD Tools (bone names kept);
- pose is built from bone directions / two-bone IK, not by copying source local rotations;
- stance feet are anchored in world space, the root (センター) is re-derived from those
  anchors, and both legs are solved with a two-bone IK;
- foot contact uses a one-frame-entry + hysteresis-release detector (the old 2-frame
  entry debounce dropped genuine single-frame stances, which let the root drift);
- a reach projection moves the hip center (not bone lengths) toward any stance anchor
  that would be farther than the target PMX's own thigh+shin length;
- the foot target has a hard floor guard using the rest ankle, toe joint and the lowest
  rest toe mesh point, so pitched heels and toes cannot sink below the ground;
- arm/forearm roll uses a continuity-tracked elbow-plane reference (rate limited), hand
  orientation is transported from the previous frame (no rest-angle hard clamp), foot
  yaw/pitch follow a slew-limited state with release/landing blends, and the root center
  is smoothed and speed limited to avoid contact-switch teleports;
- default follows the source root/steps travel (foot-planted root solve); --in-place pins
  the root XY at the rest hip position if a fixed-stage take is wanted instead;
- knee and elbow are pure hinges (no twist), with flexion limits; the knee pole is the
  character's forward direction (with a source-knee fallback for extreme poses);
- ankle pitch is limited, the stance foot is flat, spine/neck/clavicle/wrist get a gentle
  total-rotation clamp;
- センター location AND rotation are keyed;
- MMD leg-IK toggle=0 property curves are written into the VMD, so the FK leg keys are
  not overridden by the PMX's own leg IK.  The toes are left at rest because a 24-joint
  source has no toe joint (the 足首 foot bone carries the foot pitch).

This replaces the old full_solver.py mapping and its per-frame lowest-vertex grounding.
See full_solver_说明.txt and EDGE_SMPL24_to_崩铁素体_骨骼映射表.txt in the project root.
"""

import argparse
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
FPS = 30.0

# ---------------------------------------------------------------------------
# EDGE SMPL-24 definition
# ---------------------------------------------------------------------------
EDGE_NAMES = [
    "Pelvis", "L_Hip", "R_Hip", "Spine1", "L_Knee", "R_Knee", "Spine2",
    "L_Ankle", "R_Ankle", "Spine3", "L_Foot", "R_Foot", "Neck",
    "L_Collar", "R_Collar", "Head", "L_Shoulder", "R_Shoulder",
    "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist", "L_Hand", "R_Hand",
]
IDX = {name: i for i, name in enumerate(EDGE_NAMES)}

# target bone -> what it represents (documentation + report)
TARGET_SOURCE = {
    "センター": "Pelvis (root position + yaw)",
    "上半身": "Spine1",
    "上半身2": "Spine2 (+Spine3 folded into the upper torso)",
    "首": "Neck",
    "頭": "Head (follows the neck direction)",
    "左肩": "L_Collar", "右肩": "R_Collar",
    "左腕": "L_Shoulder", "右腕": "R_Shoulder",
    "左ひじ": "L_Elbow", "右ひじ": "R_Elbow",
    "左手首": "L_Wrist", "右手首": "R_Wrist",
    "左足": "L_Hip", "右足": "R_Hip",
    "左ひざ": "L_Knee", "右ひざ": "R_Knee",
    "左足首": "L_Ankle", "右足首": "R_Ankle",
}

ROT_KEY_BONES = [
    "上半身", "上半身2", "首", "頭",
    "左肩", "右肩", "左腕", "右腕", "左ひじ", "右ひじ",
    "左手首", "右手首",
    "左足", "右足", "左ひざ", "右ひざ", "左足首", "右足首",
]
ALL_KEY_BONES = ["センター"] + ROT_KEY_BONES

# Gentle total-rotation limits (degrees from the rest orientation).  These are safety
# clamps, not per-axis anatomical ROM tables.
JOINT_CLAMP_DEG = {
    "上半身": 50.0,
    "上半身2": 50.0,
    "首": 45.0,
    "頭": 40.0,
    "左肩": 60.0,
    "右肩": 60.0,
}

# Source foot rest vectors, Y-up offsets converted to Blender Z-up (x, -z, y).
SRC_FOOT_REST = {
    "L": Vector((0.04105436, -0.12204243, -0.06028581)),
    "R": Vector((-0.03483987, -0.13032329, -0.06210566)),
}

SIDES = {
    "L": dict(
        src_hip="L_Hip", src_knee="L_Knee", src_ankle="L_Ankle", src_foot="L_Foot",
        src_collar="L_Collar", src_shoulder="L_Shoulder", src_elbow="L_Elbow",
        src_wrist="L_Wrist", src_hand="L_Hand",
        mmd_thigh="左足", mmd_shin="左ひざ", mmd_foot="左足首", mmd_toe="左つま先",
        mmd_collar="左肩", mmd_upper="左腕", mmd_forearm="左ひじ", mmd_hand="左手首",
    ),
    "R": dict(
        src_hip="R_Hip", src_knee="R_Knee", src_ankle="R_Ankle", src_foot="R_Foot",
        src_collar="R_Collar", src_shoulder="R_Shoulder", src_elbow="R_Elbow",
        src_wrist="R_Wrist", src_hand="R_Hand",
        mmd_thigh="右足", mmd_shin="右ひざ", mmd_foot="右足首", mmd_toe="右つま先",
        mmd_collar="右肩", mmd_upper="右腕", mmd_forearm="右ひじ", mmd_hand="右手首",
    ),
}


class RetargetError(RuntimeError):
    pass


def log(msg):
    print("[retarget] " + str(msg), flush=True)


# ---------------------------------------------------------------------------
# small math helpers
# ---------------------------------------------------------------------------
def clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def safe_normalize(v, fallback=None):
    v = Vector(v)
    if v.length < 1e-9:
        if fallback is None:
            return Vector((0.0, 0.0, 1.0))
        return Vector(fallback).normalized()
    return v / v.length


def frame_from_y(y_dir, x_hint):
    """Return a 3x3 rotation whose local X/Y/Z are (x_hint, y_dir, x cross y).

    It matches the Blender/MMD Tools bone convention used by this PMX: local Y is
    the bone direction and local X is the hinge/lateral axis.
    """
    y = safe_normalize(y_dir, (0.0, 0.0, 1.0))
    x = Vector(x_hint)
    x = x - y * x.dot(y)
    if x.length < 1e-6:
        tmp = Vector((1.0, 0.0, 0.0)) if abs(y.x) < 0.9 else Vector((0.0, 1.0, 0.0))
        x = tmp - y * tmp.dot(y)
    x.normalize()
    z = x.cross(y)
    if z.length < 1e-9:
        raise RetargetError("degenerate frame")
    z.normalize()
    return Matrix((x, y, z)).transposed()


def matrix_from_y_roll_reference(y_dir, x_ref, full_x=False):
    """Like frame_from_y, with x_ref allowed to be non-perpendicular.

    full_x=True projects x_ref into the plane normal to y (used for fixed-axis
    hinges); full_x=False is only a legibility alias.
    """
    y = safe_normalize(y_dir, (0.0, 0.0, 1.0))
    x = Vector(x_ref) - y * Vector(x_ref).dot(y)
    if x.length < 1e-6:
        tmp = Vector((1.0, 0.0, 0.0)) if abs(y.x) < 0.9 else Vector((0.0, 1.0, 0.0))
        x = tmp - y * tmp.dot(y)
    x.normalize()
    z = x.cross(y).normalized()
    return Matrix((x, y, z)).transposed()


def clamp_quat_angle(q, max_deg):
    q = q.copy()
    q.normalize()
    if q.w < 0.0:
        q.negate()
    ang = 2.0 * math.acos(clamp(q.w, -1.0, 1.0))
    limit = math.radians(max_deg)
    if ang > limit:
        if ang < 1e-7:
            return q
        axis = Vector((q.x, q.y, q.z))
        if axis.length < 1e-9:
            return Quaternion((1.0, 0.0, 0.0, 0.0))
        q = Quaternion(axis.normalized(), limit)
    return q


def quat_off_axis(q):
    """Fraction of the rotation axis that is not local X (0 = pure X hinge)."""
    q = q.copy()
    q.normalize()
    if q.w < 0:
        q.negate()
    ang = 2.0 * math.acos(clamp(q.w, -1.0, 1.0))
    v = Vector((q.x, q.y, q.z))
    if v.length < 1e-9 or ang < 1e-6:
        return 0.0, math.degrees(ang)
    return (math.hypot(v.y, v.z) / v.length), math.degrees(ang)


def angle_deg(a, b):
    a = Vector(a)
    b = Vector(b)
    if a.length < 1e-9 or b.length < 1e-9:
        return 0.0
    found = clamp(a.normalized().dot(b.normalized()), -1.0, 1.0)
    return math.degrees(math.acos(found))


def foot_yaw_pitch(v):
    """Yaw (x/-y) and toe-down pitch of a foot vector, radians."""
    v = Vector(v)
    yaw = math.atan2(v.x, -v.y)
    pitch = math.atan2(-v.z, math.hypot(v.x, v.y))
    return yaw, pitch


def smooth_rows(arr, window):
    arr = np.asarray(arr, dtype=np.float64)
    if window <= 1 or len(arr) == 0:
        return arr.copy()
    half = window // 2
    out = np.empty_like(arr)
    n = len(arr)
    for i in range(n):
        a = max(0, i - half)
        b = min(n, i + half + 1)
        out[i] = arr[a:b].mean(axis=0)
    return out


def rate_limit_series(arr, max_step, unwrap=False):
    """Slew-rate limit a 1D time series, chasing the original at ≤max_step/frame."""
    arr = np.asarray(arr, dtype=np.float64)
    if len(arr) == 0:
        return arr.copy()
    if unwrap:
        arr = np.unwrap(arr)
    out = np.empty_like(arr)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = out[i - 1] + clamp(arr[i] - out[i - 1], -max_step, max_step)
    return out


def normalize_rows(arr, fallback=(1.0, 0.0, 0.0)):
    arr = np.asarray(arr, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    out = arr / np.maximum(norms, 1e-9)
    bad = norms[:, 0] < 1e-8
    if bad.any():
        out[bad] = np.asarray(fallback, dtype=np.float64)
    return out


# ---------------------------------------------------------------------------
# two-bone IK with a fixed hinge axis
# ---------------------------------------------------------------------------
def solve_two_bone(root, target, l1, l2, pole_hint, max_flex_deg, hinge_ref, pole_fallback=None):
    """Analytic 2-bone IK with a pure hinge.

    Returns actual end (clamped to the reachable range), mid joint, segment directions,
    hinge axis, flexion angle, target error and whether the reach was clamped.
    """
    root = Vector(root)
    target = Vector(target)
    dvec = target - root
    d_raw = dvec.length
    if d_raw < 1e-9:
        dvec = Vector((0.0, 0.0, -(l1 + l2)))
        d_raw = l1 + l2
    d_dir = dvec / d_raw

    max_flex = math.radians(max_flex_deg)
    d_min = math.sqrt(max(0.0, l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * math.cos(max_flex)))
    d_max = max(l1 + l2 - 1e-6, d_min + 1e-9)
    d = clamp(d_raw, d_min, d_max)
    end = root + d_dir * d

    pole = Vector(pole_hint) - d_dir * Vector(pole_hint).dot(d_dir)
    if pole.length < 1e-4 and pole_fallback is not None:
        pole = Vector(pole_fallback) - d_dir * Vector(pole_fallback).dot(d_dir)
    if pole.length < 1e-6:
        tmp = Vector((0.0, 0.0, 1.0)) if abs(d_dir.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        pole = tmp - d_dir * tmp.dot(d_dir)
    pole.normalize()

    cos_root = clamp((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d), -1.0, 1.0)
    sin_root = math.sqrt(max(0.0, 1.0 - cos_root * cos_root))
    mid = root + l1 * (cos_root * d_dir + sin_root * pole)

    upper_dir = safe_normalize(mid - root)
    lower_dir = safe_normalize(end - mid)
    flex = angle_deg(upper_dir, lower_dir)

    h = upper_dir.cross(lower_dir)
    if flex < 1.0 or h.length < 1e-6:
        h = Vector(hinge_ref) - upper_dir * Vector(hinge_ref).dot(upper_dir)
    if h.length < 1e-9:
        tmp = Vector((0.0, 0.0, 1.0)) if abs(upper_dir.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        h = tmp - upper_dir * tmp.dot(upper_dir)
    h.normalize()
    if h.dot(hinge_ref) < 0.0:
        h.negate()

    return {
        "root": root.copy(),
        "mid": mid,
        "end": end,
        "upper_dir": upper_dir,
        "lower_dir": lower_dir,
        "hinge": h,
        "flex_deg": flex,
        "target_error": (target - end).length,
        "reach_clamped": (abs(d - d_raw) > 1e-6),
        "target": target.copy(),
    }


# ---------------------------------------------------------------------------
# source loading / preparation
# ---------------------------------------------------------------------------
def load_source_joints(path, source_up, max_frames=0):
    a = np.load(path)
    if a.ndim == 2 and a.shape[1] == 72:
        a = a.reshape(-1, 24, 3)
    if a.ndim != 3 or a.shape[1:] != (24, 3):
        raise RetargetError(
            "EDGE joints must have shape (T,24,3) or (T,72), got %r" % (a.shape,)
        )
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise RetargetError("source joints contain NaN/Inf")
    if max_frames and max_frames > 0:
        a = a[:max_frames]
    if source_up == "y":
        a = np.stack([a[..., 0], -a[..., 2], a[..., 1]], axis=-1)
    log("Source joints: %s shape=%s" % (path, a.shape))
    return a


def load_contacts(path, frames):
    if not path:
        return None
    a = np.load(path)
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] < 2:
        raise RetargetError("contacts must be a 2D array with at least 2 columns, got %r" % (a.shape,))
    if a.shape[0] != frames:
        raise RetargetError("contacts length %d != joint frames %d" % (a.shape[0], frames))
    return a[:, :2] > 0.5


def debounce_contact(mask, enter=2, exit_=2):
    mask = [bool(v) for v in mask]
    out = []
    state = False
    on = 0
    off = 0
    for v in mask:
        if v:
            on += 1
            off = 0
        else:
            off += 1
            on = 0
        if not state and on >= enter:
            state = True
        elif state and off >= exit_:
            state = False
        out.append(state)
    return out


def hysteresis_contact(enter_mask, hold_mask, exit_frames):
    """A single low/slow frame can start a stance; it ends only after the foot
    leaves the release zone for `exit_frames` consecutive frames.

    This avoids the old 2-frame entry debounce dropping genuine single-frame
    ground touches (which let the root drift and the swing foot sink).
    """
    out = []
    state = False
    off = 0
    for enter, hold in zip(enter_mask, hold_mask):
        if not state:
            if enter:
                state = True
                off = 0
        else:
            if hold:
                off = 0
            else:
                off += 1
            if off >= exit_frames:
                state = False
                off = 0
        out.append(state)
    return out


def prepare_source(P, args, contacts_path):
    P = P.copy()
    T = len(P)

    foot_l = P[:, IDX["L_Foot"]]
    foot_r = P[:, IDX["R_Foot"]]
    ground = float(min(foot_l[:, 2].min(), foot_r[:, 2].min()))
    P[..., 2] -= ground

    hipc = 0.5 * (P[:, IDX["L_Hip"]] + P[:, IDX["R_Hip"]])
    ref_xy = hipc[0, :2].copy()
    P[..., 0] -= ref_xy[0]
    P[..., 1] -= ref_xy[1]
    hipc = 0.5 * (P[:, IDX["L_Hip"]] + P[:, IDX["R_Hip"]])
    ref_z = float(np.median(hipc[:, 2]))

    # Collar line: smooth it for the root yaw; keep the raw line for torso twist.
    collar = P[:, IDX["L_Collar"]] - P[:, IDX["R_Collar"]]
    collar[:, 2] = 0.0
    collar = normalize_rows(collar)
    collar_s = normalize_rows(smooth_rows(collar, 7))
    root_left = collar_s
    root_forward = np.stack(
        [root_left[:, 1], -root_left[:, 0], np.zeros(T, dtype=np.float64)], axis=1
    )
    root_forward = normalize_rows(root_forward)

    # raw contact detection
    if contacts_path:
        raw = load_contacts(contacts_path, T)
        contact = np.zeros((T, 2), dtype=bool)
        for i in range(2):
            contact[:, i] = debounce_contact(raw[:, i].tolist())
        contact_source = "file:" + os.path.basename(contacts_path)
    else:
        fl = P[:, IDX["L_Foot"]].copy()
        fr = P[:, IDX["R_Foot"]].copy()
        speeds = []
        for p in (fl, fr):
            sp = np.zeros(T, dtype=np.float64)
            if T > 1:
                sp[1:] = np.linalg.norm(np.diff(p, axis=0), axis=1)
            speeds.append(sp)
        min_foot = np.minimum(fl[:, 2], fr[:, 2])
        W = 15
        local_floor = np.empty(T, dtype=np.float64)
        for t in range(T):
            a = max(0, t - W)
            b = min(T, t + W + 1)
            local_floor[t] = min_foot[a:b].min()
        raw = np.zeros((T, 2), dtype=bool)
        heights = np.empty((T, 2), dtype=np.float64)
        for i, p in enumerate((fl, fr)):
            other = fr[:, 2] if i == 0 else fl[:, 2]
            heights[:, i] = p[:, 2] - local_floor
            relative = p[:, 2] - np.minimum(p[:, 2], other)
            raw[:, i] = (
                (heights[:, i] < args.contact_height)
                & (relative < args.contact_relative)
                & (speeds[i] < args.contact_speed)
            )
        contact = np.zeros((T, 2), dtype=bool)
        for i in range(2):
            hold = (
                (heights[:, i] <= args.contact_exit_height)
                & (speeds[i] <= args.contact_exit_speed)
            )
            contact[:, i] = hysteresis_contact(
                raw[:, i].tolist(), hold.tolist(), max(1, int(args.contact_exit_frames))
            )
        contact_source = "geometric:hysteresis"

    # source foot yaw/pitch deltas relative to the EDGE T-pose foot vector
    foot_deltas = []
    for side in ("L", "R"):
        d = SIDES[side]
        v = P[:, IDX[d["src_foot"]]] - P[:, IDX[d["src_ankle"]]]
        yaws = np.empty(T, dtype=np.float64)
        pitches = np.empty(T, dtype=np.float64)
        for t in range(T):
            yaw, pitch = foot_yaw_pitch(v[t])
            yaws[t] = yaw
            pitches[t] = pitch
        ry, rp = foot_yaw_pitch(SRC_FOOT_REST[side])
        foot_deltas.append((yaws - ry, pitches - rp))

    # leg lengths
    leg_len = {}
    leg_seg = {}
    for side in ("L", "R"):
        d = SIDES[side]
        hip = P[:, IDX[d["src_hip"]]]
        knee = P[:, IDX[d["src_knee"]]]
        ankle = P[:, IDX[d["src_ankle"]]]
        l1 = np.linalg.norm(knee - hip, axis=1)
        l2 = np.linalg.norm(ankle - knee, axis=1)
        leg_len[side] = float(np.median(l1 + l2))
        leg_seg[side] = (float(np.median(l1)), float(np.median(l2)))

    arm_seg = {}
    for side in ("L", "R"):
        d = SIDES[side]
        shoulder = P[:, IDX[d["src_shoulder"]]]
        elbow = P[:, IDX[d["src_elbow"]]]
        wrist = P[:, IDX[d["src_wrist"]]]
        arm_seg[side] = (
            float(np.median(np.linalg.norm(elbow - shoulder, axis=1))),
            float(np.median(np.linalg.norm(wrist - elbow, axis=1))),
        )

    return {
        "P": P,
        "T": T,
        "ground": ground,
        "ref_z": ref_z,
        "hipc": hipc,
        "root_left": root_left,
        "root_forward": root_forward,
        "contact": contact,
        "contact_source": contact_source,
        "foot_yaw_delta": {"L": foot_deltas[0][0], "R": foot_deltas[1][0]},
        "foot_pitch_delta": {"L": foot_deltas[0][1], "R": foot_deltas[1][1]},
        "leg_len": leg_len,
        "leg_seg": leg_seg,
        "arm_seg": arm_seg,
    }


# ---------------------------------------------------------------------------
# Blender / PMX side
# ---------------------------------------------------------------------------
def enable_mmd_tools():
    for mod in ("bl_ext.blender_org.mmd_tools", "mmd_tools"):
        try:
            bpy.ops.preferences.addon_enable(module=mod)
            log("MMD Tools enabled: " + mod)
            return
        except Exception:
            pass
    raise RetargetError("MMD Tools add-on could not be enabled")


def import_pmx(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    enable_mmd_tools()
    log("Importing PMX: " + path)
    bpy.ops.mmd_tools.import_model(
        filepath=path,
        types={"ARMATURE", "MESH"},
        scale=0.08,
        rename_bones=False,
        clean_model=False,
        fix_bone_order=False,
        fix_ik_links=False,
        apply_bone_fixed_axis=False,
    )
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if arm is None:
        raise RetargetError("PMX imported but no armature")
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise RetargetError("PMX imported but no mesh")
    log("armature %s: %d bones; meshes: %d" % (arm.name, len(arm.data.bones), len(meshes)))
    return arm, meshes


def mute_leg_ik(arm):
    n = 0
    for pb in arm.pose.bones:
        for c in pb.constraints:
            if c.type == "IK" or c.name.startswith("mmd_ik_limit"):
                c.mute = True
                n += 1
    log("muted IK/IK-limit constraints: %d (D-bone drivers left active)" % n)


def bone_order(arm):
    order = []

    def walk(b):
        order.append(b)
        for c in b.children:
            walk(c)

    for b in arm.data.bones:
        if b.parent is None:
            walk(b)
    return order


def collect_target_rest(arm, meshes):
    M_rest = {}
    R_rest = {}
    head_rest = {}
    for b in arm.data.bones:
        m = (arm.matrix_world @ b.matrix_local).copy()
        M_rest[b.name] = m
        R_rest[b.name] = m.to_3x3()
        head_rest[b.name] = m.translation.copy()

    mesh_floor = 0.0
    for obj in meshes:
        zs = [(obj.matrix_world @ v.co).z for v in obj.data.vertices]
        if zs:
            mesh_floor = min(mesh_floor, min(zs))
    log("mesh rest floor (min vertex z): %.4f" % mesh_floor)

    tgt_leg_len = {}
    tgt_leg_seg = {}
    for side in ("L", "R"):
        d = SIDES[side]
        hip = head_rest[d["mmd_thigh"]]
        knee = head_rest[d["mmd_shin"]]
        ankle = head_rest[d["mmd_foot"]]
        tgt_leg_seg[side] = ((knee - hip).length, (ankle - knee).length)
        tgt_leg_len[side] = sum(tgt_leg_seg[side])

    # Lowest rest vertex of each foot/toe mesh region (e.g. Danica's 足先EX or
    # 崩铁's toe mesh).  A toe joint head alone underestimates the tip: on
    # pointed/high-heel shoes the toe tip can be several cm lower once pitched.
    # Use this point as an extra floor constraint in the swing-foot guard.
    toe_tip_offset = {}
    for side, prefix in (("L", "左"), ("R", "右")):
        foot_head = head_rest[SIDES[side]["mmd_foot"]]
        best = None
        best_z = 1e30
        for obj in meshes:
            gnames = [g.name for g in obj.vertex_groups]
            M = obj.matrix_world
            for v in obj.data.vertices:
                for g in v.groups:
                    nm = gnames[g.group]
                    if g.weight > 0.25 and (nm.startswith(prefix + "足") or nm.startswith(prefix + "つま先")):
                        p = M @ v.co
                        if p.z < best_z:
                            best_z = p.z
                            best = p.copy()
                        break
        if best is None:
            best = head_rest[SIDES[side]["mmd_toe"]].copy()
        toe_tip_offset[side] = best - foot_head

    target = {
        "M_rest": M_rest,
        "R_rest": R_rest,
        "head_rest": head_rest,
        "mesh_floor": mesh_floor,
        "hip_center_rest": 0.5 * (head_rest["左足"] + head_rest["右足"]),
        "center_head_rest": head_rest["センター"],
        "leg_len": tgt_leg_len,
        "leg_seg": tgt_leg_seg,
        "foot_flat_z": {s: head_rest[SIDES[s]["mmd_foot"]].z - mesh_floor for s in ("L", "R")},
        "toe_offset": {s: head_rest[SIDES[s]["mmd_toe"]] - head_rest[SIDES[s]["mmd_foot"]] for s in ("L", "R")},
        "toe_floor_z": {s: head_rest[SIDES[s]["mmd_toe"]].z - mesh_floor for s in ("L", "R")},
        "toe_tip_offset": toe_tip_offset,
        "arm_len": {},
        "foot_rest": {s: R_rest[SIDES[s]["mmd_foot"]].copy() for s in ("L", "R")},
        "hand_rest": {s: R_rest[SIDES[s]["mmd_hand"]].copy() for s in ("L", "R")},
        "upper_rest_dir": {s: safe_normalize(head_rest[SIDES[s]["mmd_forearm"]] - head_rest[SIDES[s]["mmd_upper"]]) for s in ("L", "R")},
        "hand_rest_dir": {
            s: (R_rest[SIDES[s]["mmd_hand"]] @ Vector((0.0, 1.0, 0.0))).normalized()
            for s in ("L", "R")
        },
        "rest_x_upper": {s: (R_rest[SIDES[s]["mmd_upper"]] @ Vector((1.0, 0.0, 0.0))).normalized() for s in ("L", "R")},
    }
    for side in ("L", "R"):
        d = SIDES[side]
        target["arm_len"][side] = (
            (head_rest[d["mmd_forearm"]] - head_rest[d["mmd_upper"]]).length,
            (head_rest[d["mmd_hand"]] - head_rest[d["mmd_forearm"]]).length,
        )
    return target


# ---------------------------------------------------------------------------
# arguments
# ---------------------------------------------------------------------------
def parse_args():
    default_joints = os.environ.get("DANCE_SOURCE_NPY") or ""
    if not default_joints:
        candidate = os.path.join(PROJECT_DIR, "dance_output.npy")
        if os.path.isfile(candidate):
            default_joints = candidate
    parser = argparse.ArgumentParser(description="EDGE SMPL-24 -> MMD retarget")
    parser.add_argument("--joints", default=default_joints)
    parser.add_argument("--pmx", default=os.environ.get("DANCE_PMX_PATH") or "")
    parser.add_argument("--out-vmd", default="")
    parser.add_argument("--contacts", default="")
    parser.add_argument("--source-up", choices=["y", "z"], default="y")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--contact-height", type=float, default=0.10)
    parser.add_argument("--contact-relative", type=float, default=0.05)
    parser.add_argument("--contact-speed", type=float, default=0.016)
    parser.add_argument("--contact-exit-height", type=float, default=0.12,
                        help="release a stance when the foot is above this height (m)")
    parser.add_argument("--contact-exit-speed", type=float, default=0.03,
                        help="release a stance when the foot is faster than this (m/frame)")
    parser.add_argument("--contact-exit-frames", type=int, default=2,
                        help="consecutive release frames required to leave a stance")
    parser.add_argument("--foot-clearance", type=float, default=0.01,
                        help="extra sole/toe clearance for swing feet (m)")
    parser.add_argument("--root-smoothing", type=int, default=2)
    parser.add_argument("--hip-smoothing", type=int, default=3,
                        help="centered moving-average radius for the source hip-center trajectory")
    parser.add_argument("--root-post-smoothing", type=int, default=0,
                        help="centered moving-average radius for the final root correction")
    parser.add_argument("--root-step-max", type=float, default=0.05,
                        help="max root-center speed in metres/frame (0 = off)")
    parser.add_argument("--in-place", dest="in_place", action="store_true", default=False,
                        help="pin the root XY at the rest hip position (optional fixed-stage mode)")
    parser.add_argument("--travel", dest="in_place", action="store_false",
                        help="keep the source root/steps travel (default)")
    parser.add_argument("--knee-max", type=float, default=150.0)
    parser.add_argument("--elbow-max", type=float, default=145.0)
    parser.add_argument("--arm-roll-step", type=float, default=15.0,
                        help="max elbow-plane/arm-roll axis rotation per frame (deg)")
    parser.add_argument("--foot-yaw-step", type=float, default=30.0,
                        help="max source-foot yaw chase rate per frame (deg)")
    parser.add_argument("--foot-pitch-step", type=float, default=20.0,
                        help="max source-foot pitch chase rate per frame (deg)")
    parser.add_argument("--foot-release-frames", type=int, default=2,
                        help="blend stance->swing foot orientation over this many frames")
    parser.add_argument("--foot-pre-flat-frames", type=int, default=6,
                        help="pre-flatten swing foot over this many frames before landing")
    parser.add_argument("--ankle-pitch-min", type=float, default=-35.0)
    parser.add_argument("--ankle-pitch-max", type=float, default=40.0)
    argv = sys.argv
    tail = argv[argv.index("--") + 1:] if "--" in argv else []
    args = parser.parse_args(tail)
    if not args.joints:
        parser.error("--joints is required")
    if not args.pmx:
        parser.error("--pmx is required")
    if not os.path.isfile(args.joints):
        parser.error("--joints not found: " + args.joints)
    if not os.path.isfile(args.pmx):
        parser.error("--pmx not found: " + args.pmx)
    if args.contact_exit_height < args.contact_height:
        parser.error("--contact-exit-height must be >= --contact-height")
    if args.contact_exit_speed < args.contact_speed:
        parser.error("--contact-exit-speed must be >= --contact-speed")
    stem = os.path.splitext(os.path.basename(args.joints))[0]
    if not args.out_vmd:
        result_dir = os.environ.get("DANCE_RESULT_DIR") or os.path.join(PROJECT_DIR, "result")
        vmd_name = os.environ.get("DANCE_VMD_NAME") or (stem + ".vmd")
        args.out_vmd = os.path.join(result_dir, vmd_name)
    else:
        args.out_vmd = os.path.abspath(args.out_vmd)
    os.makedirs(os.path.dirname(args.out_vmd) or ".", exist_ok=True)
    return args


# ---------------------------------------------------------------------------
# main retarget
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    args = parse_args()

    P = load_source_joints(args.joints, args.source_up, args.max_frames)
    src = prepare_source(P, args, args.contacts)
    T = src["T"]
    for side in ("L", "R"):
        src["foot_yaw_delta"][side] = rate_limit_series(
            src["foot_yaw_delta"][side], math.radians(args.foot_yaw_step), unwrap=True
        )
        src["foot_pitch_delta"][side] = rate_limit_series(
            src["foot_pitch_delta"][side], math.radians(args.foot_pitch_step)
        )
    log("frames=%d contact=%s L=%d R=%d either=%d" % (
        T, src["contact_source"],
        int(src["contact"][:, 0].sum()), int(src["contact"][:, 1].sum()),
        int((src["contact"][:, 0] | src["contact"][:, 1]).sum()),
    ))

    arm, meshes = import_pmx(args.pmx)
    missing = [n for n in ALL_KEY_BONES + ["左つま先", "右つま先"] if n not in arm.data.bones]
    if missing:
        raise RetargetError("target PMX is missing mapped bones: " + ", ".join(missing))
    mute_leg_ik(arm)
    tgt = collect_target_rest(arm, meshes)

    # scale: match leg lengths (legs are what the foot solver depends on)
    s_common = 0.5 * (
        tgt["leg_len"]["L"] / src["leg_len"]["L"] +
        tgt["leg_len"]["R"] / src["leg_len"]["R"]
    )
    leg_scale = {s: tgt["leg_len"][s] / src["leg_len"][s] for s in ("L", "R")}
    log("target leg lengths L=%.4f R=%.4f; source L=%.4f R=%.4f; scale common=%.4f" % (
        tgt["leg_len"]["L"], tgt["leg_len"]["R"], src["leg_len"]["L"], src["leg_len"]["R"], s_common
    ))

    M_rest = tgt["M_rest"]
    center_rest = M_rest["センター"]
    center_head_rest = M_rest["センター"].translation.copy()
    hexc_rest = tgt["hip_center_rest"]
    h_rel = hexc_rest - center_head_rest
    P = src["P"]
    hipc = src["hipc"]
    # The generated EDGE hip root has single-frame jumps up to ~0.19 m (the
    # 627 frame of Vows of the Sea is one).  Smooth the source hip-centre
    # trajectory before using it as the root base so the next solve does not
    # turn that impulse into a whole-body hop.  Foot anchors/IK still run after.
    if args.hip_smoothing > 0:
        hipc = smooth_rows(hipc, args.hip_smoothing * 2 + 1)
        log("hip-center smoothing: radius %d frames" % args.hip_smoothing)
    H_rest = hexc_rest
    H_base = np.empty((T, 3), dtype=np.float64)
    for t in range(T):
        H_base[t] = np.array(H_rest) + s_common * np.array([
            hipc[t, 0], hipc[t, 1], hipc[t, 2] - src["ref_z"]
        ])
    if args.in_place:
        H_base[:, 0] = H_rest.x
        H_base[:, 1] = H_rest.y
        log("in-place mode: root XY pinned at (%.3f, %.3f)" % (H_rest.x, H_rest.y))
    else:
        log("travel mode: preserving source root XY travel (foot-planted)")

    # ------------------------------------------------------------------
    # pass 1: base root + leg IK, collect base foot positions
    # ------------------------------------------------------------------
    def yaw_matrix(t):
        yaw = math.atan2(src["root_left"][t, 1], src["root_left"][t, 0])
        return Matrix.Rotation(yaw, 3, "Z")

    def target_leg_root(H, D, side):
        return Vector(H) + D @ (tgt["head_rest"][SIDES[side]["mmd_thigh"]] - hexc_rest)

    def target_center_pose(H, D):
        C = Vector(H) - D @ h_rel
        Rc = D @ center_rest.to_3x3()
        M = Rc.to_4x4()
        M.translation = C
        return M

    def leg_pole(target_root, target_ankle, t, side):
        d = SIDES[side]
        sh = Vector(P[t, IDX[d["src_hip"]]])
        sk = Vector(P[t, IDX[d["src_knee"]]])
        sa = Vector(P[t, IDX[d["src_ankle"]]])
        off = sk - sh
        dd = sa - sh
        if dd.length > 1e-8:
            off = off - dd * (off.dot(dd) / dd.length_squared)
        return Vector(src["root_forward"][t]), off

    base_ankle = np.zeros((T, 2, 3), dtype=np.float64)
    base_knee = np.zeros((T, 2, 3), dtype=np.float64)
    base_meta = []
    for t in range(T):
        H = H_base[t]
        D = yaw_matrix(t)
        for i, side in enumerate(("L", "R")):
            d = SIDES[side]
            leg_root = target_leg_root(H, D, side)
            src_rel = Vector(P[t, IDX[d["src_ankle"]]]) - Vector(P[t, IDX[d["src_hip"]]])
            target = leg_root + src_rel * leg_scale[side]
            pole, fallback = leg_pole(leg_root, target, t, side)
            hinge_ref = Vector(src["root_left"][t])
            ik = solve_two_bone(
                leg_root, target, *tgt["leg_seg"][side], pole, args.knee_max, hinge_ref, fallback
            )
            base_ankle[t, i] = np.array(ik["end"])
            base_knee[t, i] = np.array(ik["mid"])
            base_meta.append((ik["flex_deg"], ik["target_error"], ik["reach_clamped"]))
        if t % max(1, T // 10) == 0:
            log("base pass %d/%d" % (t + 1, T))

    # ------------------------------------------------------------------
    # anchors and root correction
    # ------------------------------------------------------------------
    contact = src["contact"]
    far = np.array([np.nan, np.nan, np.nan], dtype=np.float64)
    anchors = np.full((T, 2, 3), np.nan, dtype=np.float64)
    delta_raw = np.zeros((T, 3), dtype=np.float64)
    prev_delta = Vector((0.0, 0.0, 0.0))
    for t in range(T):
        for i, side in enumerate(("L", "R")):
            if contact[t, i]:
                if t == 0 or not contact[t - 1, i]:
                    b = Vector(base_ankle[t, i])
                    dx = 0.0 if args.in_place else prev_delta.x
                    dy = 0.0 if args.in_place else prev_delta.y
                    anchor = Vector((
                        b.x + dx,
                        b.y + dy,
                        tgt["foot_flat_z"][side],
                    ))
                    anchors[t, i] = np.array(anchor)
                elif t > 0 and np.isnan(anchors[t - 1, i, 0]):
                    b = Vector(base_ankle[t, i])
                    dx = 0.0 if args.in_place else prev_delta.x
                    dy = 0.0 if args.in_place else prev_delta.y
                    anchors[t, i] = np.array(Vector((
                        b.x + dx, b.y + dy, tgt["foot_flat_z"][side]
                    )))
                else:
                    anchors[t, i] = anchors[t - 1, i]
            else:
                anchors[t, i] = far
        active = []
        for i, side in enumerate(("L", "R")):
            if contact[t, i] and np.isfinite(anchors[t, i, 0]):
                a = Vector(anchors[t, i])
                b = Vector(base_ankle[t, i])
                active.append(a - b)
        if active:
            d = Vector((0.0, 0.0, 0.0))
            for v in active:
                d += v
            d /= len(active)
            if args.in_place:
                d.x = 0.0
                d.y = 0.0
        else:
            d = prev_delta.copy()
        delta_raw[t] = np.array(d)
        prev_delta = d

    if args.root_smoothing > 0:
        delta = smooth_rows(delta_raw, args.root_smoothing * 2 + 1)
    else:
        delta = delta_raw.copy()
    # Length-fit root projection.  Limb rotations are already solved with the
    # target PMX's own thigh/shin lengths by the two-bone IK.  What is still
    # missing is the root's reach budget: after averaging two anchor deltas the
    # hip can be farther from a planted ankle than the target leg can reach.
    # Project the hip center toward those anchors until every stance foot is
    # within its own target thigh+shin length.  In-place mode deliberately
    # skips this (X/Y are pinned there).
    root_before_reach = delta.copy()
    if not args.in_place:
        reach_margin = 0.004
        for _ in range(25):
            worst = 0.0
            for t in range(T):
                D = yaw_matrix(t)
                Hf = Vector(H_base[t]) + Vector(delta[t])
                for i, side in enumerate(("L", "R")):
                    if not (contact[t, i] and np.isfinite(anchors[t, i, 0])):
                        continue
                    leg_root = Hf + D @ (
                        tgt["head_rest"][SIDES[side]["mmd_thigh"]] - hexc_rest
                    )
                    e = Vector(anchors[t, i]) - leg_root
                    dist = e.length
                    allowed = tgt["leg_len"][side] - reach_margin
                    if dist > allowed + 1e-6:
                        excess = dist - allowed
                        worst = max(worst, excess)
                        delta[t] += np.array(e) * (0.7 * excess / dist)
            if worst < 0.0005:
                break
    reach_shift = np.linalg.norm(delta - root_before_reach, axis=1)
    reach_adjusted_frames = int((reach_shift > 1e-5).sum())
    reach_max_shift = float(reach_shift.max()) if T else 0.0
    log("root reach projection: adjusted %d frames, max shift %.4f m" % (
        reach_adjusted_frames, reach_max_shift))
    if args.root_post_smoothing > 0:
        delta = smooth_rows(delta, args.root_post_smoothing * 2 + 1)
    if (not args.in_place) and args.root_step_max > 0.0 and T > 0:
        # The anchor average + reach projection can jump when support switches
        # between one and two feet.  Slew-limit the actual center-bone
        # trajectory, then rebuild the hip center for the same pose.  A few
        # stance frames may become short of reach; the leg IK clamps them
        # instead of letting the whole body teleport.
        max_step = float(args.root_step_max)
        center_limited = np.empty((T, 3), dtype=np.float64)
        prev_c = None
        for t in range(T):
            D = yaw_matrix(t)
            h_cur = Vector(H_base[t]) + Vector(delta[t])
            c_cur = h_cur - D @ h_rel
            if prev_c is not None:
                diff = c_cur - prev_c
                if diff.length > max_step:
                    c_cur = prev_c + diff * (max_step / diff.length)
            center_limited[t] = np.array(c_cur)
            prev_c = c_cur
        for t in range(T):
            D = yaw_matrix(t)
            h_cur = Vector(center_limited[t]) + D @ h_rel
            delta[t] = np.array(h_cur) - np.array(H_base[t])
        log("root center slew limit: %.4f m/frame" % max_step)
    log("root correction: mean=%.4f m, max=%.4f m (smoothing=%d)" % (
        float(np.linalg.norm(delta, axis=1).mean()),
        float(np.linalg.norm(delta, axis=1).max()),
        args.root_smoothing,
    ))

    # ------------------------------------------------------------------
    # target action / pose bones
    # ------------------------------------------------------------------
    scene = bpy.context.scene
    scene.render.fps = 30
    scene.frame_start = 0
    scene.frame_end = T - 1
    if arm.animation_data is None:
        arm.animation_data_create()
    if arm.animation_data.action is not None:
        arm.animation_data.action = None
    action = bpy.data.actions.new("EDGE_Retarget")
    arm.animation_data.action = action
    for n in ALL_KEY_BONES:
        arm.pose.bones[n].rotation_mode = "QUATERNION"
        arm.pose.bones[n].location = (0.0, 0.0, 0.0)
    for pb in arm.pose.bones:
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb.location = (0.0, 0.0, 0.0)

    order = bone_order(arm)
    M_rest_inv = {n: M_rest[n].inverted() for n in M_rest}

    stats = {
        "knee_flex_max": 0.0, "elbow_flex_max": 0.0,
        "knee_reach_clamped": 0, "elbow_reach_clamped": 0,
        "leg_target_err_max": 0.0, "arm_target_err_max": 0.0,
        "clamp_counts": {},
        "hinge_offaxis_max": 0.0,
        "knee_basis_twist_max": 0.0,
        "knee_eff_twist_max": 0.0,
        "elbow_basis_twist_max": 0.0,
        "elbow_eff_twist_max": 0.0,
        "hinge_eff_offaxis": {"L_knee": 0.0, "L_elbow": 0.0, "R_knee": 0.0, "R_elbow": 0.0},
        "hinge_eff_angle_max": {"L_knee": 0.0, "L_elbow": 0.0, "R_knee": 0.0, "R_elbow": 0.0},
        "knee_basis_offaxis": {"L": 0.0, "R": 0.0},
        "contact_slide_max": 0.0, "contact_slide_sum": 0.0, "contact_frames": 0,
        "contact_z_err_max": 0.0, "contact_z_err_sum": 0.0,
        "foot_penetration_max": 0.0,
        "foot_floor_clamped": 0,
    }
    prev_quats = {}
    arm_hinge_prev = {"L": None, "R": None}
    arm_pole_prev = {"L": None, "R": None}
    hand_orient_prev = {"L": None, "R": None}
    foot_swing_age = {"L": 0, "R": 0}
    foot_release_pos = {"L": None, "R": None}
    foot_yaw_state = {
        "L": float(src["foot_yaw_delta"]["L"][0]) if T else 0.0,
        "R": float(src["foot_yaw_delta"]["R"][0]) if T else 0.0,
    }
    frame_meta = []

    def head_matrix(bone, M_pose):
        parent = bone.parent
        if parent is None:
            return M_rest[bone.name].copy()
        return M_pose[parent.name] @ (M_rest_inv[parent.name] @ M_rest[bone.name])

    def note_clamp(name, q_before, q_after):
        diff = max(
            abs(q_before.w - q_after.w), abs(q_before.x - q_after.x),
            abs(q_before.y - q_after.y), abs(q_before.z - q_after.z),
        )
        if diff > 1e-5:
            stats["clamp_counts"][name] = stats["clamp_counts"].get(name, 0) + 1

    def source_arm_data(t, side):
        d = SIDES[side]
        S = Vector(P[t, IDX[d["src_shoulder"]]])
        E = Vector(P[t, IDX[d["src_elbow"]]])
        W = Vector(P[t, IDX[d["src_wrist"]]])
        Hnd = Vector(P[t, IDX[d["src_hand"]]])
        u = E - S
        v = W - E
        w = W - S
        phi = angle_deg(u, v)
        pole = Vector((0.0, 1.0, 0.0))
        if w.length > 1e-8 and u.length > 1e-8:
            wd = w / w.length
            off = u - wd * u.dot(wd)
            if off.length > 1e-6:
                pole = off
            else:
                # straight arm: pole only matters for the fallback hinge frame
                pole = Vector(src["root_forward"][t])
        return S, E, W, Hnd, u, v, w, phi, pole

    def source_chest_frame(t):
        left = Vector(src["root_left"][t])
        raw = Vector(P[t, IDX["L_Collar"]] - P[t, IDX["R_Collar"]])
        if raw.length < 1e-8:
            raw = left.copy()
        return raw, left

    log("baking %d frames..." % T)
    for t in range(T):
        final_hip = Vector(H_base[t]) + Vector(delta[t])
        D = yaw_matrix(t)
        R_center = D @ center_rest.to_3x3()
        C_world = final_hip - D @ h_rel

        M_pose = {}
        basis_q = {}
        basis_loc = {}
        desired = {}
        pending_leg = {}

        # --- source torso frames ------------------------------------------------
        raw_collar, root_left = source_chest_frame(t)
        root_forward = Vector(src["root_forward"][t])
        y_upper = safe_normalize(
            Vector(P[t, IDX["Spine2"]]) - Vector(P[t, IDX["Spine1"]]), (0, 0, 1)
        )
        y_chest = safe_normalize(
            Vector(P[t, IDX["Neck"]]) - Vector(P[t, IDX["Spine2"]]), (0, 0, 1)
        )
        y_neck = safe_normalize(
            Vector(P[t, IDX["Head"]]) - Vector(P[t, IDX["Neck"]]), (0, 0, 1)
        )
        desired["上半身"] = frame_from_y(y_upper, root_left)
        desired["上半身2"] = frame_from_y(y_chest, raw_collar)
        desired["首"] = frame_from_y(y_neck, raw_collar)
        desired["頭"] = frame_from_y(y_neck, raw_collar)

        # chest back for the clavicle roll
        R_chest = desired["上半身2"]
        chest_back = R_chest @ Vector((0.0, 0.0, -1.0))

        for side in ("L", "R"):
            d = SIDES[side]
            y_clav = safe_normalize(
                Vector(P[t, IDX[d["src_shoulder"]]]) - Vector(P[t, IDX[d["src_collar"]]]),
                tuple(root_left),
            )
            desired[d["mmd_collar"]] = frame_from_y(y_clav, chest_back)
            hand_dir = safe_normalize(
                Vector(P[t, IDX[d["src_hand"]]]) - Vector(P[t, IDX[d["src_wrist"]]]),
                tuple(tgt["hand_rest_dir"][side]),
            )
            # Transport the hand roll from the previous frame instead of
            # taking a fresh shortest-arc rotation from the rest hand every
            # frame.  The latter flips ~180 degrees when a wrist direction
            # passes near the antipode of rest (seen as 140-degree local jumps).
            hand_prev = hand_orient_prev[side]
            if hand_prev is None:
                q_min = tgt["hand_rest_dir"][side].rotation_difference(hand_dir)
                R_hand = q_min.to_matrix() @ tgt["hand_rest"][side]
            else:
                cur_y = (hand_prev @ Vector((0.0, 1.0, 0.0))).normalized()
                dq = cur_y.rotation_difference(hand_dir)
                R_hand = dq.to_matrix() @ hand_prev
            hand_orient_prev[side] = R_hand.copy()
            desired[d["mmd_hand"]] = R_hand

        # --- source arm info + arm IK is solved when DFS reaches the upper arm
        arm_info = {}
        for side in ("L", "R"):
            arm_info[side] = source_arm_data(t, side)

        # --- leg final targets and foot states --------------------------------
        # Persistent, slew-limited foot yaw.  During stance it is frozen (the
        # planted foot does not twist); during swing it chases the cleaned
        # source yaw but can rotate at most foot_yaw_step per frame.  Contact
        # entry therefore never snaps the yaw, even when the source foot
        # direction itself flips 180 degrees in one frame.
        for side in ("L", "R"):
            i = 0 if side == "L" else 1
            if contact[t, i]:
                foot_swing_age[side] = 0
            else:
                foot_swing_age[side] += 1
                target_yaw = float(src["foot_yaw_delta"][side][t])
                max_yaw = math.radians(max(0.0, float(args.foot_yaw_step)))
                d_yaw = (target_yaw - foot_yaw_state[side] + math.pi) % (2.0 * math.pi) - math.pi
                foot_yaw_state[side] += clamp(d_yaw, -max_yaw, max_yaw)

        foot_state = {}
        release_n = max(1, int(args.foot_release_frames))
        for i, side in enumerate(("L", "R")):
            is_stance = bool(contact[t, i])
            age = foot_swing_age[side]
            release_w = 1.0
            if age < release_n:
                w = age / float(release_n)
                release_w = w * w * (3.0 - 2.0 * w)
            if is_stance and np.isfinite(anchors[t, i, 0]):
                target = Vector(anchors[t, i])
            else:
                raw_swing_target = Vector(base_ankle[t, i]) + Vector(delta[t])
                if (not is_stance) and age < release_n and foot_release_pos[side] is not None:
                    target = Vector(foot_release_pos[side]).lerp(raw_swing_target, release_w)
                else:
                    target = raw_swing_target.copy()
            if is_stance:
                yaw = foot_yaw_state[side]
                pitch = 0.0
            else:
                yaw = foot_yaw_state[side]
                pitch = clamp(
                    float(src["foot_pitch_delta"][side][t]),
                    math.radians(args.ankle_pitch_min), math.radians(args.ankle_pitch_max),
                )
                # Stance -> swing: ease the pitch out of the flat stance over a
                # few frames; yaw is already continuous through foot_yaw_state.
                if age < release_n:
                    pitch *= release_w
                # Swing -> stance: pre-flatten the pitch over the last frames
                # before the detected landing.  Yaw is frozen at landing.
                pre = max(0, int(args.foot_pre_flat_frames))
                if pre > 0:
                    for k in range(1, pre + 1):
                        if t + k < T and contact[t + k, i]:
                            f = clamp((pre + 1 - k) / float(pre), 0.0, 1.0)
                            f = f * f * (3.0 - 2.0 * f)
                            pitch *= (1.0 - f)
                            break
            R_target = (
                Matrix.Rotation(yaw, 3, "Z")
                @ Matrix.Rotation(pitch, 3, "X")
                @ tgt["foot_rest"][side]
            )
            # Hard sole/toe floor guard.  Q is the target rotation relative to
            # the foot's rest orientation; use the actual blended orientation
            # so the guard matches what is emitted.
            Q = R_target @ tgt["foot_rest"][side].transposed()
            toe_drop = (Q @ tgt["toe_offset"][side]).z
            tip_drop = (Q @ tgt["toe_tip_offset"][side]).z
            clearance = max(0.0, float(args.foot_clearance)) if not is_stance else 0.0
            min_ankle_z = max(
                tgt["foot_flat_z"][side],
                tgt["toe_floor_z"][side] - toe_drop,
                tgt["mesh_floor"] + 0.002 - tip_drop,
            ) + clearance
            if target.z < min_ankle_z - 1e-9:
                target.z = min_ankle_z
                stats["foot_floor_clamped"] += 1
            if is_stance:
                foot_release_pos[side] = target.copy()
            foot_state[side] = dict(is_stance=is_stance, target=target, orient=R_target)

        # ------------------------------------------------------------------
        # DFS pose construction
        # ------------------------------------------------------------------
        def head_world(bone):
            return head_matrix(bone, M_pose)

        def set_rotation(bone, R_des, max_deg=None):
            Mh = head_world(bone)
            Md = R_des.to_4x4()
            Md.translation = Mh.translation
            Mb = Mh.inverted() @ Md
            q = Mb.to_quaternion()
            q.normalize()
            q_after = clamp_quat_angle(q, max_deg) if max_deg is not None else q
            note_clamp(bone.name, q, q_after)
            M_pose[bone.name] = Mh @ q_after.to_matrix().to_4x4()
            basis_q[bone.name] = q_after
            return q_after

        def set_center():
            Mh = head_world(arm.data.bones["センター"])
            Md = R_center.to_4x4()
            Md.translation = C_world
            Mb = Mh.inverted() @ Md
            q = Mb.to_quaternion()
            q.normalize()
            M_pose["センター"] = Md
            basis_q["センター"] = q
            basis_loc["センター"] = Mb.translation.copy()

        def solve_arm_for(side, root):
            d = SIDES[side]
            S, E, W, Hnd, u, v, w, phi, pole = arm_info[side]
            l1, l2 = tgt["arm_len"][side]
            phi_c = clamp(phi, 0.0, args.elbow_max)
            d_reach = math.sqrt(max(0.0, l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * math.cos(math.radians(phi_c))))
            if w.length < 1e-8:
                w_dir = safe_normalize(root_forward, (0, -1, 0))
            else:
                w_dir = w / w.length
            target = root + w_dir * d_reach
            # When the elbow is nearly straight, the source elbow joint is
            # close to the shoulder-wrist line and its tiny offset direction
            # is dominated by joint noise.  Use a transported previous bend
            # direction there, and blend to the measured source plane only
            # once the elbow has bent enough to make it meaningful.
            off = u - w_dir * u.dot(w_dir)
            off_len = off.length
            perpendicular_fallback = root_forward - w_dir * root_forward.dot(w_dir)
            if perpendicular_fallback.length < 1e-6:
                perpendicular_fallback = Vector((0.0, 0.0, 1.0)) - w_dir * w_dir.z
            perpendicular_fallback = safe_normalize(perpendicular_fallback, (1, 0, 0))
            src_pole = off / off_len if off_len > 1e-8 else perpendicular_fallback
            prev_pole = arm_pole_prev[side]
            if prev_pole is None:
                pole = src_pole
            else:
                transported = prev_pole - w_dir * prev_pole.dot(w_dir)
                if transported.length < 1e-6:
                    transported = perpendicular_fallback.copy()
                transported.normalize()
                weight = clamp((phi - 15.0) / 35.0, 0.0, 1.0)
                if off_len < 1e-8:
                    weight = 0.0
                dq = transported.rotation_difference(src_pole)
                total_angle = dq.angle
                if total_angle > 1e-6:
                    applied = min(total_angle * weight, math.radians(args.arm_roll_step))
                    dq_partial = dq.slerp(
                        Quaternion((1.0, 0.0, 0.0, 0.0)), 1.0 - applied / total_angle
                    )
                    pole = dq_partial @ transported
                    pole.normalize()
                else:
                    pole = transported
            arm_pole_prev[side] = pole.copy()
            q_min = tgt["upper_rest_dir"][side].rotation_difference(safe_normalize(u, (1, 0, 0)))
            x_ref = (q_min @ tgt["rest_x_upper"][side]).normalized()
            # Use the previous frame's elbow-plane normal as the roll/sign
            # reference.  x_ref here comes from a shortest-arc rest->source
            # rotation and flips sides when that arc passes near 180 degrees,
            # which caused pure 180-degree upper-arm/forearm roll snaps.
            hinge_ref = arm_hinge_prev[side] if arm_hinge_prev[side] is not None else x_ref
            ik = solve_two_bone(root, target, l1, l2, pole, args.elbow_max, hinge_ref)
            arm_hinge_prev[side] = ik["hinge"].copy()
            R_u = frame_from_y(ik["upper_dir"], ik["hinge"])
            R_f = frame_from_y(ik["lower_dir"], ik["hinge"])
            desired[d["mmd_upper"]] = R_u
            desired[d["mmd_forearm"]] = R_f
            stats["elbow_flex_max"] = max(stats["elbow_flex_max"], ik["flex_deg"])
            stats["elbow_reach_clamped"] += int(ik["reach_clamped"])
            stats["arm_target_err_max"] = max(stats["arm_target_err_max"], ik["target_error"])
            return ik

        def solve_leg_for(side, root, info):
            d = SIDES[side]
            target = info["target"]
            pole, fallback = leg_pole(root, target, t, side)
            hinge_ref = Vector(src["root_left"][t])
            ik = solve_two_bone(root, target, *tgt["leg_seg"][side], pole, args.knee_max, hinge_ref, fallback)
            if ik["reach_clamped"] and os.environ.get("DANCE_DEBUG_CLAMP"):
                log("leg IK clamped t=%d side=%s err=%.4f stance=%s root=%s target=%s" % (
                    t, side, ik["target_error"], info["is_stance"],
                    [round(x, 3) for x in root], [round(x, 3) for x in target],
                ))
            desired[d["mmd_thigh"]] = frame_from_y(ik["upper_dir"], ik["hinge"])
            desired[d["mmd_shin"]] = frame_from_y(ik["lower_dir"], ik["hinge"])
            desired[d["mmd_foot"]] = info["orient"].copy()
            stats["knee_flex_max"] = max(stats["knee_flex_max"], ik["flex_deg"])
            stats["knee_reach_clamped"] += int(ik["reach_clamped"])
            stats["leg_target_err_max"] = max(stats["leg_target_err_max"], ik["target_error"])
            info["ik"] = ik
            return ik

        for bone in order:
            name = bone.name
            if name == "センター":
                set_center()
            elif name in desired:
                set_rotation(bone, desired[name], JOINT_CLAMP_DEG.get(name))
            elif name in ("左腕", "右腕"):
                side = "L" if name.startswith("左") else "R"
                root = head_world(bone).translation
                solve_arm_for(side, root)
                set_rotation(bone, desired[name], None)
            elif name in ("左足", "右足"):
                side = "L" if name.startswith("左") else "R"
                root = head_world(bone).translation
                info = foot_state[side]
                solve_leg_for(side, root, info)
                set_rotation(bone, desired[name], None)
            elif name in ROT_KEY_BONES:
                # all mapped rotation bones should have been assigned before reaching here
                raise RetargetError("no desired rotation for " + name)
            else:
                M_pose[name] = head_world(bone)

        # hinge validation: effective child/parent relative rotation must be about local X
        for side in ("L", "R"):
            d = SIDES[side]
            R_thigh = M_pose[d["mmd_thigh"]].to_3x3()
            R_shin = M_pose[d["mmd_shin"]].to_3x3()
            R_upper = M_pose[d["mmd_upper"]].to_3x3()
            R_fore = M_pose[d["mmd_forearm"]].to_3x3()
            q_knee_eff = (R_thigh.transposed() @ R_shin).to_quaternion()
            q_elbow_eff = (R_upper.transposed() @ R_fore).to_quaternion()
            q_knee_basis = basis_q[d["mmd_shin"]]
            q_elbow_basis = basis_q[d["mmd_forearm"]]
            for q in (q_knee_eff, q_elbow_eff, q_knee_basis, q_elbow_basis):
                off, ang = quat_off_axis(q)
                stats["hinge_offaxis_max"] = max(stats["hinge_offaxis_max"], off)
            off, ang = quat_off_axis(q_knee_eff)
            stats["knee_eff_twist_max"] = max(stats["knee_eff_twist_max"], ang * off)
            off, ang = quat_off_axis(q_elbow_eff)
            stats["elbow_eff_twist_max"] = max(stats["elbow_eff_twist_max"], ang * off)
            off, ang = quat_off_axis(q_knee_basis)
            stats["knee_basis_twist_max"] = max(stats["knee_basis_twist_max"], ang * off)
            off, ang = quat_off_axis(q_elbow_basis)
            stats["elbow_basis_twist_max"] = max(stats["elbow_basis_twist_max"], ang * off)
            off, ang = quat_off_axis(q_knee_eff)
            stats["hinge_eff_offaxis"][side + "_knee"] = max(stats["hinge_eff_offaxis"][side + "_knee"], off)
            stats["hinge_eff_angle_max"][side + "_knee"] = max(stats["hinge_eff_angle_max"][side + "_knee"], ang)
            off, ang = quat_off_axis(q_elbow_eff)
            stats["hinge_eff_offaxis"][side + "_elbow"] = max(stats["hinge_eff_offaxis"][side + "_elbow"], off)
            stats["hinge_eff_angle_max"][side + "_elbow"] = max(stats["hinge_eff_angle_max"][side + "_elbow"], ang)
            off, ang = quat_off_axis(q_knee_basis)
            stats["knee_basis_offaxis"][side] = max(stats["knee_basis_offaxis"][side], off)
        # foot slide against anchors / base
        for i, side in enumerate(("L", "R")):
            if contact[t, i] and np.isfinite(anchors[t, i, 0]):
                a = Vector(anchors[t, i])
                e = Vector(foot_state[side]["ik"]["end"])
                slide = math.hypot(e.x - a.x, e.y - a.y)
                zerr = abs(e.z - a.z)
                stats["contact_frames"] += 1
                stats["contact_slide_sum"] += slide
                stats["contact_slide_max"] = max(stats["contact_slide_max"], slide)
                stats["contact_z_err_sum"] += zerr
                stats["contact_z_err_max"] = max(stats["contact_z_err_max"], zerr)

        # keyframe insertion
        for name in ALL_KEY_BONES:
            if name not in basis_q:
                raise RetargetError("missing keyed bone basis: " + name)
            q = basis_q[name].copy()
            q.normalize()
            pq = prev_quats.get(name)
            if pq is not None and q.dot(pq) < 0.0:
                q.negate()
            prev_quats[name] = q.copy()
            pb = arm.pose.bones[name]
            pb.rotation_quaternion = q
            pb.keyframe_insert("rotation_quaternion", frame=t, group=name)
            if name == "センター":
                loc = basis_loc.get("センター", Vector((0.0, 0.0, 0.0)))
                pb.location = loc
                pb.keyframe_insert("location", frame=t, group=name)

        frame_meta.append({
            "t": t,
            "hip": list(final_hip),
            "delta": list(delta[t]),
            "contact": [bool(contact[t, 0]), bool(contact[t, 1])],
        })

        if t % max(1, T // 10) == 0:
            log("Bake progress: %d%%" % int(round(100.0 * t / T)))

    # Set the MMD IK toggles off for the leg IK chains.  The action fcurves are
    # exported as VMD property animation, so the FK leg keys are not overridden
    # by MMD's own IK when the VMD is played.
    ik_toggle_bones = []
    try:
        ik_toggle_bones = add_ik_off_keys(arm, action, T)
    except Exception as exc:
        log("IK-off property keys failed (turn foot IK off manually in MMD): " + repr(exc))

    # linear interpolation
    for fc in action.fcurves:
        interp = "CONSTANT" if fc.data_path.endswith(".mmd_ik_toggle") else "LINEAR"
        for kp in fc.keyframe_points:
            kp.interpolation = interp

    scene.frame_set(0)
    log("Action: %d fcurves, frames 0..%d" % (len(action.fcurves), T - 1))

    # root travel metrics
    base_xy = np.array(H_base[:, :2])
    final_xy = np.array([m["hip"] for m in frame_meta])[:, :2]
    def bbox_range(xy):
        return (float(xy[:, 0].max() - xy[:, 0].min()), float(xy[:, 1].max() - xy[:, 1].min()))
    base_range = bbox_range(base_xy)
    final_range = bbox_range(final_xy)
    base_path = float(np.linalg.norm(np.diff(base_xy, axis=0), axis=1).sum()) if T > 1 else 0.0
    final_path = float(np.linalg.norm(np.diff(final_xy, axis=0), axis=1).sum()) if T > 1 else 0.0
    log("root XY range base=(%.3f,%.3f) final=(%.3f,%.3f); path %.3f -> %.3f m" % (
        base_range[0], base_range[1], final_range[0], final_range[1], base_path, final_path))

    # export the single deliverable: VMD
    for o in bpy.context.selected_objects:
        o.select_set(False)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    scene.frame_set(0)
    bpy.ops.mmd_tools.export_vmd(filepath=args.out_vmd, scale=12.5, use_frame_range=True)
    patch_vmd_model_name(args.out_vmd, os.path.splitext(os.path.basename(args.pmx))[0])
    log("VMD written: %s (%.2f MB)" % (args.out_vmd, os.path.getsize(args.out_vmd) / 1048576.0))

    vmd_info = inspect_vmd(args.out_vmd)

    log("VMD summary: bones=%d keys=%d maxframe=%d" % (
        vmd_info["bone_count"], vmd_info["key_count"], vmd_info["maxframe"],
    ))
    log("DONE in %.1f s" % (time.time() - t0))


def add_ik_off_keys(arm, action, T):
    """Add MMD IK-toggle=0 property curves for all IK target bones.

    MMD Tools exports these as VMD property animation.  Without it, MMD's leg IK
    can override the FK leg keys in the VMD.
    """
    names = []
    for pb in arm.pose.bones:
        for c in pb.constraints:
            if c.type == "IK":
                target = getattr(c, "subtarget", "")
                if target and target not in names:
                    names.append(target)
    made = []
    for name in names:
        if name not in arm.pose.bones:
            continue
        path = 'pose.bones["%s"].mmd_ik_toggle' % name
        fc = action.fcurves.find(path, index=0)
        if fc is None:
            fc = action.fcurves.new(path, index=0)
        fc.keyframe_points.insert(0, 0.0, options={"FAST"})
        if T > 1:
            fc.keyframe_points.insert(T - 1, 0.0, options={"FAST"})
        fc.update()
        for kp in fc.keyframe_points:
            kp.interpolation = "CONSTANT"
        made.append(name)
        pb = arm.pose.bones.get(name)
        if pb is not None and hasattr(pb, "mmd_ik_toggle"):
            pb.mmd_ik_toggle = False
    log("IK toggle=0 property keys: %s" % (", ".join(made) if made else "(none)"))
    return made


def patch_vmd_model_name(path, name):
    """Write the target PMX name into the 20-byte VMD header model-name field."""
    try:
        raw = bytearray(open(path, "rb").read())
        if len(raw) < 50:
            return
        try:
            encoded = name.encode("shift_jis")
        except UnicodeEncodeError:
            return  # keep the header empty rather than writing a mangled name
        if len(encoded) > 20:
            return
        raw[30:50] = encoded + b"\x00" * (20 - len(encoded))
        with open(path, "wb") as f:
            f.write(raw)
    except Exception as exc:
        log("VMD model-name patch skipped: " + repr(exc))


def inspect_vmd(path):
    data = open(path, "rb").read()
    if not data.startswith(b"Vocaloid Motion Data 0002"):
        raise RetargetError("VMD header is wrong")
    pos = 30
    model = data[pos:pos + 20].split(b"\x00")[0].decode("shift_jis", errors="replace")
    pos += 20
    n = int.from_bytes(data[pos:pos + 4], "little")
    pos += 4
    bones = {}
    maxframe = 0
    center_dev = 0.0
    center_keys = 0
    for _ in range(n):
        name = data[pos:pos + 15].split(b"\x00")[0].decode("shift_jis", errors="replace")
        pos += 15
        frame = int.from_bytes(data[pos:pos + 4], "little")
        pos += 4
        px, py, pz = np.frombuffer(data, dtype="<f4", count=3, offset=pos)
        pos += 12
        qx, qy, qz, qw = np.frombuffer(data, dtype="<f4", count=4, offset=pos)
        pos += 16
        pos += 64
        bones.setdefault(name, []).append(frame)
        maxframe = max(maxframe, frame)
        if name == "センター":
            center_keys += 1
            center_dev = max(center_dev, abs(float(qx)), abs(float(qy)), abs(float(qz)),
                             abs(float(qw) - 1.0) if float(qw) >= 0 else abs(float(qw) + 1.0))
    return {
        "model": model,
        "bone_count": len(bones),
        "key_count": n,
        "maxframe": maxframe,
        "bones": {k: len(v) for k, v in bones.items()},
        "center_keys": center_keys,
        "center_rotation_max_dev": center_dev,
    }



if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
