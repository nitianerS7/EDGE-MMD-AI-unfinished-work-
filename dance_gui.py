# -*- coding: utf-8 -*-
"""Tkinter front-end: WAV + PMX -> Jukebox features -> EDGE -> Blender -> VMD.

Low-VRAM flow (8 GB):
  extract_jukebox.py --device cpu   (Jukebox in CPU RAM, 0 MB VRAM)
  generate_dance.py                 (EDGE sampler, ~0.5 GB VRAM for 1:48)
  full_solver.py                    (Blender retarget/export)

12 GB+ flow: choose Jukebox device = GPU for much faster feature extraction.
A precomputed (N,150,4800) .npy can also be selected to skip Jukebox entirely.
"""
import glob
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

# Everything is resolved from this file's folder, so the whole folder can be
# renamed or moved (for example D:\EDGE dance ai 1.0) without editing paths.
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


def find_default_pmx():
    skip = {"venv", "motius", "ai", "work", "mmd_output", "result",
            "__pycache__", ".git", "node_modules"}
    for root, dirs, files in os.walk(PROJECT_DIR):
        dirs[:] = [d for d in dirs if d.lower() not in skip]
        for fn in sorted(files):
            if fn.lower().endswith(".pmx"):
                return os.path.join(root, fn)
    return ""


def find_blender():
    def version_key(path):
        parent = os.path.basename(os.path.dirname(path))
        m = re.search(r"(\d+)\.(\d+)", parent)
        return (int(m.group(1)), int(m.group(2))) if m else (0, 0)

    env = os.environ.get("BLENDER_EXE", "").strip()
    if env and os.path.isfile(env):
        return env
    local = os.path.join(PROJECT_DIR, "blender", "blender.exe")
    if os.path.isfile(local) and version_key(local) >= (4, 2):
        return local
    which = shutil.which("blender")
    if which and version_key(which) >= (4, 2):
        return which

    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    patterns = [
        os.path.join(program_files, "Blender Foundation", "Blender*", "blender.exe"),
        r"C:\Program Files\Blender Foundation\Blender*\blender.exe",
        r"D:\Program Files\Blender Foundation\Blender*\blender.exe",
        r"E:\Program Files\Blender Foundation\Blender*\blender.exe",
        os.path.join(PROJECT_DIR, "**", "blender.exe"),
    ]
    candidates = []
    for pattern in patterns:
        for path in glob.glob(pattern, recursive=True):
            if os.path.isfile(path) and version_key(path) >= (4, 2):
                candidates.append(path)
    if candidates:
        return sorted(candidates, key=version_key, reverse=True)[0]
    return ""


VENV_PYTHON = os.path.join(PROJECT_DIR, "venv", "Scripts", "python.exe")
if not os.path.isfile(VENV_PYTHON):
    VENV_PYTHON = sys.executable
EXTRACTOR = os.path.join(PROJECT_DIR, "extract_jukebox.py")
SAMPLER = os.path.join(PROJECT_DIR, "generate_dance.py")
SOLVER = os.path.join(PROJECT_DIR, "full_solver.py")
RESULT_DIR = os.path.join(PROJECT_DIR, "result")
WORK_DIR = os.path.join(PROJECT_DIR, "work")
MMD_OUT = os.path.join(PROJECT_DIR, "mmd_output")
DEFAULT_WAV = os.path.join(PROJECT_DIR, "audios", "music.wav")
if not os.path.isfile(DEFAULT_WAV):
    DEFAULT_WAV = ""
DEFAULT_PMX = find_default_pmx()
DEFAULT_BLENDER = find_blender()


def safe_stem(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    stem = re.sub(r'[<>:"/\\|?*]', "_", stem).strip(" .")
    return stem or "dance"


def kill_tree(proc):
    if proc is None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        else:
            proc.terminate()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


class DanceGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("EDGE Dance → MMD VMD")
        self.root.geometry("1000x850")
        self.root.minsize(900, 700)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.ui_q = queue.Queue()
        self.proc = None
        self.running = False
        self.cancel_requested = False
        self.value = 0.0
        self.cap = 0.0
        self.indet_label = "处理中…"
        self.vmd_path = ""
        self.wav_path = ""
        self.pmx_path = ""
        self.feature_path = ""
        self.joints_path = ""
        self.vmd_name = ""
        self.use_existing_features = False
        self.device = "cpu"

        self.blender_path = DEFAULT_BLENDER
        self.wav_var = tk.StringVar(value=DEFAULT_WAV)
        self.pmx_var = tk.StringVar(value=DEFAULT_PMX)
        self.blender_var = tk.StringVar(value=DEFAULT_BLENDER)
        self.feature_var = tk.StringVar(value="")
        self.device_var = tk.StringVar(value="cpu")
        self.out_var = tk.StringVar(value="")
        self.stage_var = tk.StringVar(value="就绪")
        self.pct_var = tk.StringVar(value="0%")
        self.status_var = tk.StringVar(value="选择 WAV 和 PMX 后开始")

        self._build()
        self._refresh_output()
        self.wav_var.trace_add("write", lambda *_: self._refresh_output())
        self._pump()
        self._poll()

    # ------------------------------------------------------------------ UI
    def _build(self):
        style = ttk.Style()
        try:
            style.theme_use("vista")
        except tk.TclError:
            try:
                style.theme_use("clam")
            except tk.TclError:
                pass
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 15, "bold"))
        style.configure("Note.TLabel", foreground="#666666")
        style.configure("Stage.TLabel", font=("Microsoft YaHei UI", 10, "bold"))
        style.configure("Status.TLabel", foreground="#333333")

        root = self.root
        root.columnconfigure(0, weight=1)
        root.rowconfigure(3, weight=1)

        ttk.Label(root, text="EDGE Dance → MMD VMD", style="Title.TLabel").grid(
            row=0, column=0, sticky="w", padx=16, pady=(12, 2)
        )
        ttk.Label(
            root,
            text="WAV → Jukebox 特征 → EDGE 采样 → Blender → result/*.vmd",
            style="Note.TLabel",
        ).grid(row=1, column=0, sticky="w", padx=16, pady=(0, 8))

        box = ttk.LabelFrame(root, text="输入 / 输出 / 低显存模式")
        box.grid(row=2, column=0, sticky="nsew", padx=16, pady=4)
        box.columnconfigure(1, weight=1)

        ttk.Label(box, text="WAV 文件").grid(row=0, column=0, sticky="w", padx=8, pady=5)
        ttk.Entry(box, textvariable=self.wav_var).grid(
            row=0, column=1, sticky="ew", padx=4, pady=5
        )
        ttk.Button(box, text="浏览…", command=self._browse_wav).grid(
            row=0, column=2, padx=8, pady=5
        )

        ttk.Label(box, text="PMX 模型").grid(row=1, column=0, sticky="w", padx=8, pady=5)
        ttk.Entry(box, textvariable=self.pmx_var).grid(
            row=1, column=1, sticky="ew", padx=4, pady=5
        )
        ttk.Button(box, text="浏览…", command=self._browse_pmx).grid(
            row=1, column=2, padx=8, pady=5
        )

        ttk.Label(box, text="Blender 程序").grid(row=2, column=0, sticky="w", padx=8, pady=5)
        ttk.Entry(box, textvariable=self.blender_var).grid(
            row=2, column=1, sticky="ew", padx=4, pady=5
        )
        ttk.Button(box, text="浏览…", command=self._browse_blender).grid(
            row=2, column=2, padx=8, pady=5
        )

        ttk.Label(box, text="Jukebox 设备").grid(row=3, column=0, sticky="w", padx=8, pady=5)
        dev = ttk.Frame(box)
        dev.grid(row=3, column=1, sticky="w", padx=4, pady=5)
        ttk.Radiobutton(
            dev, text="CPU（8GB 可用，0 显存，慢）", variable=self.device_var, value="cpu"
        ).pack(side="left")
        ttk.Radiobutton(
            dev, text="GPU（12GB+，快）", variable=self.device_var, value="cuda"
        ).pack(side="left", padx=(14, 0))

        ttk.Label(box, text="已有特征（可选）").grid(row=4, column=0, sticky="w", padx=8, pady=5)
        ttk.Entry(box, textvariable=self.feature_var).grid(
            row=4, column=1, sticky="ew", padx=4, pady=5
        )
        ttk.Button(box, text="浏览…", command=self._browse_features).grid(
            row=4, column=2, padx=8, pady=5
        )

        ttk.Label(box, text="输出 VMD").grid(row=5, column=0, sticky="w", padx=8, pady=5)
        ttk.Entry(box, textvariable=self.out_var, state="readonly").grid(
            row=5, column=1, columnspan=2, sticky="ew", padx=4, pady=5
        )

        ttk.Label(
            box,
            text="所有脚本/特征/joints/result 都在本文件夹内；PMX 和 Blender 可直接选。",
            style="Note.TLabel",
        ).grid(row=6, column=0, columnspan=3, sticky="w", padx=8, pady=(2, 2))
        ttk.Label(
            box,
            text="CPU 模式把 7.7GB Jukebox 放进系统内存，8GB 显卡只跑 EDGE 采样；"
                 "GPU 模式需要约 12GB 显存。已有特征 .npy 可跳过 Jukebox。",
            style="Note.TLabel",
        ).grid(row=7, column=0, columnspan=3, sticky="w", padx=8, pady=(0, 6))

        action = ttk.Frame(root)
        action.grid(row=3, column=0, sticky="nsew", padx=16, pady=(6, 2))
        action.columnconfigure(0, weight=1)
        action.rowconfigure(3, weight=1)

        row = ttk.Frame(action)
        row.grid(row=0, column=0, sticky="ew")
        self.start_btn = ttk.Button(row, text="开始生成", command=self._start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(row, text="停止", command=self._stop, state="disabled")
        self.stop_btn.pack(side="left", padx=8)
        self.open_btn = ttk.Button(
            row, text="打开 result 文件夹", command=self._open_result, state="disabled"
        )
        self.open_btn.pack(side="left", padx=8)

        progress = ttk.Frame(action)
        progress.grid(row=1, column=0, sticky="ew", pady=(8, 2))
        progress.columnconfigure(0, weight=1)
        self.bar = ttk.Progressbar(
            progress, orient="horizontal", mode="determinate", maximum=100.0
        )
        self.bar.grid(row=0, column=0, sticky="ew")
        ttk.Label(progress, textvariable=self.pct_var, width=10, anchor="e").grid(
            row=0, column=1, padx=(8, 0)
        )

        ttk.Label(action, textvariable=self.stage_var, style="Stage.TLabel").grid(
            row=2, column=0, sticky="w", pady=(4, 5)
        )

        self.log_text = ScrolledText(
            action,
            height=18,
            wrap="word",
            font=("Consolas", 9),
            state="disabled",
            background="#111111",
            foreground="#dddddd",
            insertbackground="#dddddd",
        )
        self.log_text.grid(row=3, column=0, sticky="nsew")

        ttk.Label(root, textvariable=self.status_var, style="Status.TLabel").grid(
            row=4, column=0, sticky="w", padx=16, pady=(3, 7)
        )

    # ------------------------------------------------------------- helpers
    def _refresh_output(self):
        wav = self.wav_var.get().strip()
        name = (safe_stem(wav) + ".vmd") if wav else "<WAV名>.vmd"
        self.out_var.set(os.path.join(RESULT_DIR, name))

    def _browse_wav(self):
        path = filedialog.askopenfilename(
            title="选择 WAV 文件",
            initialdir=os.path.join(PROJECT_DIR, "audios"),
            filetypes=[("WAV audio", "*.wav"), ("All files", "*.*")],
        )
        if path:
            self.wav_var.set(path)

    def _browse_pmx(self):
        path = filedialog.askopenfilename(
            title="选择 PMX 模型",
            initialdir=PROJECT_DIR,
            filetypes=[("PMX model", "*.pmx"), ("All files", "*.*")],
        )
        if path:
            self.pmx_var.set(path)

    def _browse_blender(self):
        initial = os.path.dirname(DEFAULT_BLENDER) if DEFAULT_BLENDER else os.environ.get(
            "ProgramFiles", r"C:\Program Files"
        )
        path = filedialog.askopenfilename(
            title="选择 Blender 可执行文件",
            initialdir=initial,
            filetypes=[("Blender", "blender.exe"), ("EXE", "*.exe"), ("All files", "*.*")],
        )
        if path:
            self.blender_var.set(path)

    def _browse_features(self):
        path = filedialog.askopenfilename(
            title="选择已预计算的 Jukebox 特征 .npy",
            initialdir=WORK_DIR,
            filetypes=[("NumPy features", "*.npy"), ("All files", "*.*")],
        )
        if path:
            self.feature_var.set(path)

    def _log_line(self, line):
        self.log_text.configure(state="normal")
        self.log_text.insert(tk.END, line + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state="disabled")

    def _ui(self, kind, *args):
        self.ui_q.put((kind, args))

    def _poll(self):
        try:
            while True:
                kind, args = self.ui_q.get_nowait()
                if kind == "log":
                    self._log_line(args[0])
                elif kind == "stage":
                    text, minimum, cap = args
                    self.stage_var.set(text)
                    self.value = max(self.value, float(minimum))
                    self.cap = max(float(cap), self.value)
                    self._update_bar()
                elif kind == "determinate":
                    pct, cap = args
                    self.bar.stop()
                    self.bar.configure(mode="determinate")
                    self.value = max(self.value, float(pct))
                    self.cap = max(float(cap), self.value)
                    self._update_bar()
                elif kind == "progress":
                    pct, cap = args
                    if float(pct) >= 55.0 and str(self.bar["mode"]) == "indeterminate":
                        self.bar.stop()
                        self.bar.configure(mode="determinate")
                        self.value = 55.0
                    self.value = max(self.value, min(100.0, float(pct)))
                    self.cap = max(self.cap, min(100.0, float(cap)))
                    self._update_bar()
                elif kind == "done":
                    self.bar.stop()
                    self.bar.configure(mode="determinate")
                    self.running = False
                    self.value = 100.0
                    self.cap = 100.0
                    self._update_bar()
                    self.status_var.set(args[0])
                    self.stage_var.set("完成")
                    self.start_btn.state(["!disabled"])
                    self.stop_btn.state(["disabled"])
                    self.open_btn.state(["!disabled"])
                elif kind == "stopped":
                    self.bar.stop()
                    self.bar.configure(mode="determinate")
                    self.running = False
                    self.cap = self.value
                    self._update_bar()
                    self.status_var.set("已停止")
                    self.stage_var.set("已停止")
                    self.start_btn.state(["!disabled"])
                    self.stop_btn.state(["disabled"])
                elif kind == "error":
                    self.bar.stop()
                    self.bar.configure(mode="determinate")
                    self.running = False
                    self.cap = self.value
                    self._update_bar()
                    self.status_var.set("失败：" + args[0])
                    self.stage_var.set("失败")
                    self.start_btn.state(["!disabled"])
                    self.stop_btn.state(["disabled"])
                    self._log_line("[GUI] ERROR: " + args[0])
                    messagebox.showerror("生成失败", args[0], parent=self.root)
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _update_bar(self):
        if str(self.bar["mode"]) == "indeterminate":
            self.pct_var.set(self.indet_label)
            return
        self.bar["value"] = self.value
        self.pct_var.set("%d%%" % int(round(self.value)))

    def _pump(self):
        if str(self.bar["mode"]) == "indeterminate":
            self.root.after(250, self._pump)
            return
        if self.running and self.value < self.cap:
            step = max(0.15, (self.cap - self.value) * 0.045)
            self.value = min(self.cap, self.value + step)
            self._update_bar()
        self.root.after(250, self._pump)

    # --------------------------------------------------------------- run
    def _start(self):
        if self.running:
            return
        wav = self.wav_var.get().strip()
        pmx = self.pmx_var.get().strip()
        feature = self.feature_var.get().strip()
        blender = self.blender_var.get().strip()
        if not os.path.isfile(wav):
            messagebox.showerror("WAV 不存在", wav or "请选择 WAV 文件", parent=self.root)
            return
        if not os.path.isfile(pmx):
            messagebox.showerror("PMX 不存在", pmx or "请选择 PMX 文件", parent=self.root)
            return
        if feature and not os.path.isfile(feature):
            messagebox.showerror("特征文件不存在", feature, parent=self.root)
            return
        if not os.path.isfile(VENV_PYTHON):
            messagebox.showerror("缺少 Python", VENV_PYTHON, parent=self.root)
            return
        if not os.path.isfile(blender):
            messagebox.showerror("缺少 Blender", blender or "请选择 blender.exe", parent=self.root)
            return

        os.makedirs(WORK_DIR, exist_ok=True)
        os.makedirs(RESULT_DIR, exist_ok=True)

        self.wav_path = os.path.abspath(wav)
        self.pmx_path = os.path.abspath(pmx)
        self.blender_path = os.path.abspath(blender)
        self.device = self.device_var.get()
        self.use_existing_features = bool(feature)
        stem = safe_stem(self.wav_path)
        self.joints_path = os.path.join(WORK_DIR, stem + "_joints.npy")
        self.feature_path = os.path.abspath(feature) if feature else os.path.join(
            WORK_DIR, stem + "_jukebox.npy"
        )
        self.vmd_name = stem + ".vmd"
        self.vmd_path = os.path.join(RESULT_DIR, self.vmd_name)
        if os.path.exists(self.vmd_path):
            if not messagebox.askyesno(
                "覆盖确认", "输出已存在，是否覆盖？\n" + self.vmd_path, parent=self.root
            ):
                return

        self.cancel_requested = False
        self.running = True
        self.value = 0.0
        self.cap = 0.0
        self._update_bar()
        self.start_btn.state(["disabled"])
        self.stop_btn.state(["!disabled"])
        self.open_btn.state(["disabled"])
        self.status_var.set("运行中…")
        self.stage_var.set("准备…")
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", tk.END)
        self.log_text.configure(state="disabled")
        self._ui("log", "=== WAV: " + self.wav_path)
        self._ui("log", "=== PMX: " + self.pmx_path)
        self._ui("log", "=== VMD: " + self.vmd_path)

        if self.use_existing_features:
            self._ui("log", "=== features (existing): " + self.feature_path)
            self.bar.stop()
            self.bar.configure(mode="determinate")
            self.value = 55.0
            self.cap = 70.0
            self._update_bar()
            self._ui("stage", "2/3 EDGE 采样（使用已有特征）…", 55.0, 70.0)
        else:
            self._ui("log", "=== features: " + self.feature_path)
            self._ui(
                "log",
                "=== Jukebox device: " + ("CPU (0 VRAM)" if self.device == "cpu" else "GPU"),
            )
            self._ui(
                "stage",
                "1/3 Jukebox 特征提取（%s）…" % ("CPU，0 显存，慢" if self.device == "cpu" else "GPU"),
                3.0,
                55.0,
            )
            self.indet_label = "Jukebox CPU…" if self.device == "cpu" else "Jukebox GPU…"
            self.bar.stop()
            self.bar.configure(mode="indeterminate")
            self.bar.start(12)
            self.pct_var.set(self.indet_label)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUNBUFFERED"] = "1"
            env["HF_ENDPOINT"] = "https://hf-mirror.com"

            if not self.use_existing_features:
                self._ui("log", "=== 1/3 Jukebox features: WAV -> .npy")
                rc = self._run_cmd(
                    [
                        VENV_PYTHON, "-u", EXTRACTOR,
                        "--wav", self.wav_path,
                        "--out", self.feature_path,
                        "--device", self.device,
                    ],
                    env,
                )
                if self.cancel_requested:
                    raise RuntimeError("cancelled")
                if rc != 0:
                    raise RuntimeError("Jukebox 特征提取失败，退出码 %d" % rc)
                if not os.path.isfile(self.feature_path):
                    raise RuntimeError("没有生成 Jukebox 特征：" + self.feature_path)
                self._ui("progress", 55.0, 55.0)

            self._ui("log", "=== 2/3 EDGE sampler: features -> joints.npy")
            self._ui("stage", "2/3 EDGE 采样…", 55.0, 70.0)
            rc = self._run_cmd(
                [
                    VENV_PYTHON, "-u", SAMPLER,
                    "--features", self.feature_path,
                    "--out", self.joints_path,
                    "--device", "auto",
                ],
                env,
            )
            if self.cancel_requested:
                raise RuntimeError("cancelled")
            if rc != 0:
                raise RuntimeError("EDGE 采样失败，退出码 %d" % rc)
            if not os.path.isfile(self.joints_path):
                raise RuntimeError("没有生成 joints 文件：" + self.joints_path)

            self._ui("log", "=== 3/3 Blender: joints + PMX -> VMD")
            self._ui("stage", "3/3 Blender：重定向、落地、导出 VMD…", 70.0, 100.0)
            env2 = env.copy()
            env2.update(
                {
                    "DANCE_SOURCE_NPY": self.joints_path,
                    "DANCE_PMX_PATH": self.pmx_path,
                    "DANCE_VMD_NAME": self.vmd_name,
                    "DANCE_RESULT_DIR": RESULT_DIR,
                    "DANCE_OUT_DIR": MMD_OUT,
                }
            )
            rc = self._run_cmd(
                [self.blender_path, "-b", "--factory-startup", "--python", SOLVER], env2
            )
            if self.cancel_requested:
                raise RuntimeError("cancelled")
            if rc != 0:
                raise RuntimeError("Blender 求解失败，退出码 %d" % rc)
            if not os.path.isfile(self.vmd_path):
                raise RuntimeError("没有找到输出 VMD：" + self.vmd_path)
            self._ui("done", "完成：" + self.vmd_path)
        except Exception as exc:
            if self.cancel_requested:
                self._ui("stopped")
            else:
                self._ui("error", str(exc))

    def _run_cmd(self, cmd, env):
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        self._ui("log", "$ " + " ".join(cmd))
        proc = subprocess.Popen(
            cmd,
            cwd=PROJECT_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            creationflags=creationflags,
        )
        self.proc = proc
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    if self.cancel_requested:
                        break
                    line = line.rstrip()
                    if line:
                        self._ui("log", line)
                        self._parse_line(line)
        finally:
            if self.cancel_requested:
                kill_tree(proc)
            rc = proc.wait()
            self.proc = None
        return rc

    def _parse_line(self, line):
        m = re.search(r"\[jukebox\] window (\d+)/(\d+)", line)
        if m:
            done, total = int(m.group(1)), max(1, int(m.group(2)))
            pct = 3.0 + 52.0 * done / total
            self._ui("determinate", pct, 55.0)
            self._ui("progress", pct, 55.0)
            self._ui("stage", "1/3 Jukebox 特征 %d/%d…" % (done, total), pct, 55.0)
            return
        if "[jukebox] saved" in line:
            self._ui("progress", 55.0, 55.0)
            self._ui("stage", "1/3 Jukebox 特征完成", 55.0, 55.0)
            return
        if "[edge] features loaded" in line:
            self._ui("progress", 56.0, 70.0)
        elif "[edge] model loaded" in line:
            self._ui("progress", 58.0, 70.0)
        elif "[edge] saved" in line:
            self._ui("progress", 70.0, 70.0)
        m = re.search(r"\[edge\] sampling (\d+)/(\d+)", line)
        if m:
            done, total = int(m.group(1)), max(1, int(m.group(2)))
            pct = 58.0 + 12.0 * done / total
            self._ui("progress", pct, 70.0)
            self._ui("stage", "2/3 EDGE 采样 %d/%d…" % (done, total), pct, 70.0)
            return
        m = re.search(r"Bake progress:\s*(\d+)%", line)
        if m:
            pct = 70.0 + 0.25 * int(m.group(1))
            self._ui("progress", pct, 96.0)
            self._ui("stage", "3/3 Blender：烘焙动作 %s%%…" % m.group(1), pct, 96.0)
            return
        if "Importing PMX" in line:
            self._ui("progress", 72.0, 100.0)
        elif "Source joints" in line:
            self._ui("progress", 74.0, 100.0)
        elif "Action:" in line:
            self._ui("progress", 92.0, 100.0)
        elif "VMD written" in line:
            self._ui("progress", 96.0, 100.0)
        elif "Preview frame" in line:
            self._ui("progress", 98.0, 100.0)
        elif "DONE in" in line:
            self._ui("progress", 100.0, 100.0)

    def _stop(self):
        if not self.running:
            return
        self.cancel_requested = True
        self.status_var.set("正在停止…")
        self._log_line("[GUI] 正在终止进程…")
        kill_tree(self.proc)

    def _open_result(self):
        try:
            os.startfile(RESULT_DIR)
        except Exception as exc:
            messagebox.showerror("无法打开", str(exc), parent=self.root)

    def _on_close(self):
        if self.running:
            if not messagebox.askyesno(
                "退出", "任务正在运行，确定停止并退出？", parent=self.root
            ):
                return
            self.cancel_requested = True
            kill_tree(self.proc)
        self.root.destroy()


def main():
    if "--self-test" in sys.argv:
        root = tk.Tk()
        root.withdraw()
        DanceGUI(root)
        root.update_idletasks()
        root.update()
        root.destroy()
        print("GUI_SELF_TEST_OK")
        return
    root = tk.Tk()
    DanceGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
