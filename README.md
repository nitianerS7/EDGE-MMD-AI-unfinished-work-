# EDGE-MMD-AI

> 用音乐生成舞蹈，再重定向到 MMD 模型并导出 VMD 的完整流水线。  
> Music-to-dance for MMD: **WAV + PMX → Jukebox features → EDGE / Motius → Blender → VMD**.

[![Status: unfinished](https://img.shields.io/badge/status-unfinished%20work-orange)](https://github.com/nitianerS7/EDGE-MMD-AI-unfinished-work-)
[![GitHub](https://img.shields.io/badge/GitHub-EDGE--MMD--AI--unfinished--work--181717?logo=github&logoColor=white)](https://github.com/nitianerS7/EDGE-MMD-AI-unfinished-work-)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Blender](https://img.shields.io/badge/Blender-4.2%2B-E87D0D?logo=blender&logoColor=white)](https://www.blender.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **非官方、未完成项目（unfinished work）**。本项目不隶属于 Stanford、OpenAI、miHoYo、Hypergryph 或任何模型/音乐版权方。
> 当前核心链路可用；`full_solver.py` 已换成带脚部锚定、两骨 IK 与膝/肘铰链约束的重定向程序，详见 [full_solver_说明.txt](full_solver_说明.txt)。
> 2026-12-29 修复：脚接触改为“单帧贴地即进入、离地滞回才释放”，并加入脚底/脚尖硬离地约束与按目标腿长移动髋心的 reach 投影；解决单帧贴地被旧版 2 帧去抖丢掉所致的根漂移和脚尖穿地。
> 2026-12-29 连续性修复：手臂/肘的 180° 翻滚换轴、手部 140° 夹紧边界翻转、脚 yaw/起落翻轴以及支撑切换时的根位瞬移已处理；全曲最大单帧局部旋转从 179.95° 降到 52.41°，根中心单帧位移 ≤5cm，全部 6525 帧网格未穿地（详见 full_solver_说明.txt）。
> 脚部仍是运动学启发式约束，不保证每个极端动作都无滑步；在 MMD 中使用时，VMD 已写入足部 IK 关闭 property，若播放器不识别再手动关闭 `左足ＩＫ`、`右足ＩＫ`、`左つま先ＩＫ`、`右つま先ＩＫ`。

---

## 项目状态

**仓库：** <https://github.com/nitianerS7/EDGE-MMD-AI-unfinished-work->

这是一个**未完成（unfinished work）**的版本，仓库名中的 `unfinished-work` 是刻意保留的：

- **已经跑通**：WAV → Jukebox 特征 → EDGE/Motius 采样 → Blender 重定向 → VMD；
- **可用**：GUI、CPU/GPU Jukebox、已有特征复用、示例 `dance_output.npy`；
- **尚未解决**：极端动作的脚部接地/滑步、不同 PMX 的通用骨链适配、手指/表情、物理和稳定性；
- **不建议**直接用于商业项目或生产环境；
- 没有发布版本、没有 CI、没有完整测试。

欢迎把它当作研究/试验项目使用，也欢迎提交 Issue/PR 一起修。

---

## 目录

- [项目状态](#项目状态)
- [这是什么](#这是什么)
- [流水线](#流水线)
- [功能](#功能)
- [环境要求](#环境要求)
- [安装](#安装)
- [快速开始：GUI](#快速开始gui)
- [命令行用法](#命令行用法)
- [目录结构](#目录结构)
- [硬件与耗时](#硬件与耗时)
- [MMD 使用说明](#mmd-使用说明)
- [Known limitations](#known-limitations)
- [Roadmap / TODO](#roadmap--todo)
- [常见问题](#常见问题)
- [第三方组件与许可](#第三方组件与许可)
- [License](#license)
- [免责声明](#免责声明)
- [贡献](#贡献)
- [致谢](#致谢)

---

## 这是什么

EDGE-MMD-AI 是一个面向 **MikuMikuDance (MMD)** 的 AI 编舞工具链：

1. 从 WAV 提取 **Jukebox** 音乐特征；
2. 用 **EDGE / Motius** 扩散模型生成 24 关节人体动作；
3. 在 **Blender** 中用 MMD Tools 把动作重定向到 PMX 模型；
4. 做腿部/脚部修正后导出 **VMD**，在 MMD 中加载。

它适合个人学习、技术研究和创作；商业使用前请确认第三方模型、音乐和素材的许可。生成结果是随机采样，**不保证**动作合理、脚不滑、不穿模或无版权风险。

## 流水线

```text
WAV
 │  extract_jukebox.py
 ▼
Jukebox features  (N, 150, 4800)  .npy
 │  generate_dance.py
 ▼
EDGE / Motius 24-joint motion  (T, 24, 3)  .npy
 │  full_solver.py  (Blender + MMD Tools)
 ▼
VMD  (MMD, 30 fps)
```

时间参数：

- 采样率：**30 fps**
- 窗口：**150 帧（5 秒）**
- 步长：**75 帧（2.5 秒）**
- 窗口数：`N = ceil((duration - 5) / 2.5) + 1`
- 输出帧数：`75 * N + 75`

## 功能

- **WAV + PMX → VMD** 的完整自动化流水线
- tkinter GUI：选择音频、模型、Blender、显存模式
- **CPU Jukebox**：8GB 显存也能跑特征提取
- **GPU Jukebox**：12GB+ 显存更快
- 支持**预计算特征**：已有 `*_jukebox.npy` 可跳过 Jukebox
- Blender 中的人体动作重定向、脚部接触锚定 + 两骨 IK、膝/肘纯铰链与关节转角限制
- 使用标准 MMD 日文骨名（`センター`、`上半身`、`左足`、`左ひざ`、`左足首` 等）；非标准命名需另适配
- 相对路径运行：整个文件夹可以改名/搬移

## 环境要求

| 组件 | 要求 |
| --- | --- |
| 操作系统 | Windows 10/11（当前仅在 Windows 测试） |
| Python | 3.10（64-bit） |
| Blender | **4.2+**，推荐 5.1 |
| MMD Tools | 4.2+（Blender 扩展） |
| GPU（可选） | NVIDIA，12GB+ 显存可用 GPU Jukebox；8GB 建议 CPU Jukebox |
| 内存 | CPU Jukebox 建议 32GB 系统内存 |
| MMD | MikuMikuDance 或兼容的 VMD 播放器 |

> 8GB 显存无法同时装载 7.7GB 的 Jukebox 和 EDGE；请使用 CPU Jukebox 或预先计算好的特征。

## 安装

### 1. 获取代码

```powershell
git clone https://github.com/nitianerS7/EDGE-MMD-AI-unfinished-work-.git "EDGE MMD AI"
cd "EDGE MMD AI"
```

### 2. Python 环境

```powershell
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -U pip
```

`启动GUI.bat` 默认使用本文件夹的 `venv\Scripts\python.exe`。如果你不用 venv，请修改 bat 或直接运行 `python dance_gui.py`。

### 3. 安装 Motius 与 Jukebox

本仓库**不包含** `Motius/`（约 850MB，上游自带 `.git` 和历史），请单独克隆：

```powershell
git clone https://github.com/ZeyuLing/Motius.git Motius
python -m pip install -e "Motius[music-to-dance]"
python -m pip install "jukemirlib @ git+https://github.com/rodrigo-castellon/jukemirlib.git"
```

> 上游 Motius：<https://github.com/ZeyuLing/Motius>  
> 本项目在本地 Motius 上做过少量进度输出适配；使用原版 Motius 时功能仍可用，只是进度日志可能较粗。
> 如果 `pip install -e "Motius[music-to-dance]"` 在你的环境失败，请按 Motius README 安装它自己的依赖。

### 4. 下载 EDGE 权重

`ai/` 目录保留配置和模型卡，但**不包含** 197MB 的 `model.safetensors`。请从 Hugging Face 获取：

```powershell
python -m pip install -U huggingface_hub
huggingface-cli download ZeyuLing/Motius-EDGE-AISTPP --local-dir ai
```

模型卡：<https://huggingface.co/ZeyuLing/Motius-EDGE-AISTPP>  
EDGE 原仓库：<https://github.com/Stanford-TML/EDGE>

### 5. 安装 Blender 与 MMD Tools

- Blender：<https://www.blender.org/download/>
- MMD Tools：<https://github.com/UuuNyaa/blender_mmd_tools>

在 Blender 的 Preferences → Add-ons 中启用 MMD Tools。
`full_solver.py` 需要 **Blender 4.2+**，并使用 `mmd_tools` 导入 PMX/导出 VMD。

### 6. 准备自己的素材

本仓库**不包含**任何 PMX 模型、音乐、VMD 或渲染结果。请准备：

- 你自己的 `.wav` 音乐（仅 WAV；MP3 请先转码）
- 你自己的 `.pmx` 模型
- 对应的贴图/材质文件

可放在项目文件夹或任意位置，GUI 里选择即可。

## 快速开始：GUI

双击：

```text
启动GUI.bat
```

然后在面板中：

1. **WAV 文件**：选择歌曲；
2. **PMX 模型**：选择模型（放在项目文件夹内时 GUI 会自动找到）；
3. **Blender 程序**：一般会自动找到 4.2+；如果不对，点“浏览”选择 `blender.exe`；
4. **Jukebox 设备**：
   - `CPU（8GB 可用，0 显存，慢）`
   - `GPU（12GB+，快）`
5. **已有特征（可选）**：选择已经算好的 `*_jukebox.npy`，跳过 Jukebox；
6. 点击 **开始生成**。

最终交付只有一个文件：

```text
result\<WAV名>.vmd            # 最终 VMD
```

`work\` 下的 Jukebox 特征和 EDGE 关节是可复用的中间缓存，不是最终输出。Blender
重定向阶段只写 VMD，不再生成 blend、report 或预览图。

## 命令行用法

以下命令都在项目根目录执行，使用项目 venv。

### 1. Jukebox 特征

```powershell
.\venv\Scripts\python.exe -u extract_jukebox.py `
  --wav "audios\music.wav" `
  --out "work\music_jukebox.npy" `
  --device cpu
```

- `--device cpu|cuda|auto`
- CPU：约 7.7GB 系统内存，5 秒窗口约 53 秒（测试机）
- GPU：约 11GB 显存，速度取决于显卡

### 2. EDGE 采样

```powershell
.\venv\Scripts\python.exe -u generate_dance.py `
  --features "work\music_jukebox.npy" `
  --out "work\music_joints.npy" `
  --device auto
```

输出为 `(T, 24, 3)` 的 numpy 数组。可在 GUI 中勾选“已有特征”跳过 Jukebox。

### 3. Blender 重定向并导出 VMD

```powershell
$env:DANCE_SOURCE_NPY   = "D:\path\to\work\music_joints.npy"
$env:DANCE_PMX_PATH     = "D:\path\to\model.pmx"
$env:DANCE_VMD_NAME     = "music.vmd"
$env:DANCE_RESULT_DIR   = "D:\path\to\result"

& "C:\Program Files\Blender Foundation\Blender 5.1\blender.exe" `
  -b --factory-startup --python "full_solver.py"
```

`full_solver.py` 支持的环境变量：

| 变量 | 含义 |
| --- | --- |
| `DANCE_SOURCE_NPY` | EDGE 24 关节 `.npy` |
| `DANCE_PMX_PATH` | PMX 模型路径 |
| `DANCE_VMD_NAME` | 输出 VMD 文件名 |
| `DANCE_RESULT_DIR` | VMD 输出目录 |

当前 `full_solver.py` 默认保留源动作的走位（`--travel`：根跟随脚步/位移，脚部锚定）；若要把根 XY 固定在原地，加 `--in-place`。重定向程序只写 VMD，不再生成 blend、report 或预览图；完整参数与限制见 [full_solver_说明.txt](full_solver_说明.txt)。旧的 BVH 输入分支已随旧求解器一起被替换。

## 目录结构

```text
EDGE-MMD-AI/
├─ dance_gui.py           # tkinter GUI
├─ extract_jukebox.py     # WAV -> Jukebox 特征
├─ generate_dance.py      # 特征 -> EDGE 24 关节
├─ generate_joints.py     # 旧版兼容脚本
├─ full_solver.py         # Blender 重定向/导出 VMD
├─ full_solver_说明.txt   # 重定向程序参数、约束与限制
├─ EDGE_SMPL24_to_崩铁素体_骨骼映射表.txt
├─ 启动GUI.bat            # %~dp0 相对启动
├─ ai/                    # 模型配置 + 模型卡（权重需自行下载）
├─ Motius/                # 上游依赖（.gitignore，不随仓库分发）
├─ audios/                # 你的音乐（.gitignore）
├─ work/                  # 中间特征/joints（.gitignore）
├─ result/                # 最终 VMD（.gitignore）
├─ dance_output.npy       # 15 秒示例 joints（可选）
├─ README.md
├─ LICENSE
└─ .gitignore
```

## 硬件与耗时

测试环境参考（非硬性要求）：

| 步骤 | 设备 | 观察值 |
| --- | --- | --- |
| Jukebox 5 秒窗口 | CPU | 约 **53 秒** / 窗口 |
| Jukebox 5 秒窗口 | GPU 12GB | 数秒 / 窗口，显存接近 11GB |
| EDGE 15 秒 | GPU | 约 **2 秒**（50 DDIM steps） |
| Blender 450 帧 | CPU | 约 **45–90 秒** |
| 8GB GPU 全流程 | — | **OOM**（Jukebox 7.7GB + 其他） |

建议：

- **8GB 显存**：Jukebox 用 `--device cpu`，EDGE 用 GPU；
- **12GB+ 显存**：Jukebox/EDGE 都用 GPU；
- 已有 `*_jukebox.npy` 时直接复用，不要重复提取。

## MMD 使用说明

1. 在 MMD 中加载**原始 PMX**模型；
2. 加载 `result\<WAV名>.vmd`；
3. **足部 IK**：当前 VMD 已写入四根足 IK（`左足ＩＫ`、`右足ＩＫ`、`左つま先ＩＫ`、`右つま先ＩＫ`）的 `mmd_ik_toggle=0` property 动画，正常播放会自动关闭它们；若你的播放器不读取 VMD property，请手动关闭；
4. 如果模型有 `左足D` / `左ひざD` / `左足首D` 等变形骨，确保它们由标准腿链驱动，不要重复 key；
5. 脚部已有滞回接触锚定、按目标腿长的髋心 reach 投影、脚底/脚尖硬离地约束；不同鞋型和极端动作仍建议抽查变形网格，必要时调整接触阈值。

## Known limitations

- **脚部接地/滑步/浮空**：AI 生成的动作本身没有物理约束；`full_solver.py` 现在用滞回接触 + 脚踝锚点 + 两骨 IK + 髋心 reach 投影 + 脚底/脚尖硬离地做运动学修正，但接触判定是启发式，特殊鞋型或极端动作下仍建议检查；如果要把根固定在原地，用 `--in-place`。
- **手指/表情**：EDGE 24 关节不包含手指和表情，VMD 中不会生成这些通道。
- **随机性**：EDGE 采样 seed 固定为 7（见 `generate_dance.py`）；同一特征重跑结果一致，想要多样性需自行改 seed，目前没有风格选择。
- **模型适配**：`full_solver.py` 需要标准 MMD 日文骨名（`センター`、`上半身`、`上半身2`、`首`、`頭`、`肩`、`腕`、`ひじ`、`手首`、`足`、`ひざ`、`足首` 等）；缺骨会直接报错。不同命名/腿链的模型需要另适配。
- **MMD Tools/Blender 版本**：需要 Blender 4.2+；低版本可能导入/导出失败。
- **仅 WAV**：输入音乐仅支持 WAV；MP3 请先转码。
- **商业/版权**：生成动作和第三方模型/音乐的使用需自行确认授权。

## Roadmap / TODO

这是 `unfinished-work` 仓库，以下按优先级记录未完成项：

- [x] WAV → Jukebox 特征（CPU/GPU）
- [x] Jukebox 特征 → EDGE/Motius 24 关节
- [x] Blender + MMD Tools 重定向与 VMD 导出
- [x] GUI 与相对路径启动
- [ ] 更稳定的极端动作脚部接地/防滑/防浮空（已加入接触锚定与腿部 IK，接触判定仍是启发式）
- [ ] 不同 PMX 腿链/足 IK 结构的自动识别
- [ ] 支撑脚切换时的平滑过渡，避免高度突变
- [ ] 手指、表情、物理（头发/裙摆）支持
- [ ] 自动化回归测试与 CI（Blender headless）
- [ ] 英文文档与示例素材说明

## 常见问题

**Q: GUI 报 “PMX 不存在”？**  
把 `.pmx` 放进项目文件夹，或用“浏览”选择。模型贴图路径也要保持完整。

**Q: 8GB 显存 OOM？**  
Jukebox 改用 `CPU`，或用已算好的 `*_jukebox.npy`。EDGE 本身显存占用较小。

**Q: Blender 找不到 / 版本不对？**  
GUI 需要 Blender 4.2+。点“浏览”手动选择 `blender.exe`；确认 MMD Tools 已启用。

**Q: 生成的 VMD 在 MMD 里脚滑/浮空？**  
VMD 会写入足部 IK 关闭 property；若播放器不识别，请手动关闭四根足 IK。当前版本使用脚踝锚点 + 两骨 IK，但极端动作仍可能需要手动 K 帧，详见 [full_solver_说明.txt](full_solver_说明.txt)。

**Q: 可以用 MP3 吗？**  
建议先转成 WAV（44.1kHz/48kHz，16-bit PCM）。

**Q: `Motius/` 为什么没有随仓库提供？**  
它约 850MB，自带 `.git` 和 checkpoints；请按 [安装](#安装) 克隆上游。`ai/model.safetensors` 同理需要单独下载。

## 第三方组件与许可

本项目**不包含**以下组件的源码或权重，使用时请遵守各自许可：

| 组件 | 用途 | 许可/来源 |
| --- | --- | --- |
| [EDGE](https://github.com/Stanford-TML/EDGE) | 舞蹈生成模型 | MIT（见上游） |
| [Motius](https://github.com/ZeyuLing/Motius) | EDGE 运行时/管线 | MIT（见上游） |
| [Motius-EDGE-AISTPP](https://huggingface.co/ZeyuLing/Motius-EDGE-AISTPP) | EDGE checkpoint | 见模型卡 |
| [Jukebox / jukemirlib](https://github.com/openai/jukebox) | 音乐特征 | 见上游 |
| [Blender](https://www.blender.org/) | 3D/重定向 | GPL |
| [MMD Tools](https://github.com/UuuNyaa/blender_mmd_tools) | PMX/VMD 导入导出 | 见上游 |
| MikuMikuDance | VMD 播放 | 见官方 |
| PMX 模型/音乐 | 测试素材 | 版权归原作者，**不随仓库分发** |

EDGE 原论文：

> Tseng et al., *EDGE: Editable Dance Generation From Music*, CVPR 2023.

## License

本仓库中**由本项目作者编写的代码**采用 **MIT License**，见 [LICENSE](LICENSE)。

第三方组件（EDGE、Motius、Jukebox、MMD Tools、Blender 等）仍按其各自许可证分发；本仓库不包含它们的源码或权重。模型、音乐、PMX 等素材的版权归各自权利人所有。

## 免责声明

- 本项目是**非官方**的学习/研究项目，与 Stanford、OpenAI、miHoYo、Hypergryph 等无隶属关系。
- AI 生成的动作可能畸形、穿模、滑步或不符合物理；作者不对生成结果作任何保证。
- 使用者需自行确保输入的音乐、模型、贴图等素材来源合法，并遵守其许可。
- 请勿将本项目用于违法、侵权、色情暴力或其他不当用途。
- 使用本项目造成的任何直接或间接损失，作者及贡献者不承担责任。

## 贡献

欢迎 Issue / PR：

1. Fork 本仓库；
2. 创建分支：`git checkout -b feat/your-feature`；
3. 提交前确认没有把模型、音乐、VMD、`venv/`、`Motius/` 或大权重加入 Git；
4. 提交 PR，说明改动和测试环境（Blender 版本、模型、GPU）。

适合贡献的方向：

- 脚部接地/滑步修正
- 不同 PMX 骨骼命名/腿链适配
- GUI 体验、错误提示
- 文档、英文翻译
- 性能优化（CPU/GPU 显存）

## 致谢

- [EDGE](https://github.com/Stanford-TML/EDGE) 与 [Motius](https://github.com/ZeyuLing/Motius) 提供舞蹈生成模型和运行时；
- [OpenAI Jukebox](https://github.com/openai/jukebox) / [jukemirlib](https://github.com/rodrigo-castellon/jukemirlib) 提供音乐特征；
- [Blender](https://www.blender.org/) 与 [MMD Tools](https://github.com/UuuNyaa/blender_mmd_tools) 提供 MMD 管线；
- 以及所有测试模型、音乐和反馈的朋友。

---

如果这个项目对你有帮助，欢迎 Star；使用前请先阅读 [Known limitations](#known-limitations) 和 [免责声明](#免责声明)。
