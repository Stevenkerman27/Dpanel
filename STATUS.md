# 项目状态

更新：2026-12-14（分支：`master`，唯一状态入口；历史演变见 `git log`）。

Web 结果页显示半透明尾迹，视角中心和缩放仅按壁面计算。

## 当前主线能力

- **固定尾迹主线（基本成熟）**：PyTorch P1 Galerkin 弱壁面 + `pressure` Kutta（默认）+ `area` 同节点后缘恢复，支持无标签闭合外壁自动尖脊识别、镜像对称装配、连续翼根势跃传递、六构型参数化放样库（`screen`/`design`/`check`）、精确 Trefftz 诱导阻力 `CDi`、固定拓扑外壁隐式伴随（逐源块 checkpoint 降显存）及本地浏览器工作台（`tools/web`）。
- **自由尾迹主线（P0 已收口，进入 P1）**：
  - 全仓活跃代码、测试、Web 与文档已彻底移除一刀切的 `physical_accuracy_accepted=False` 字段。
  - [p1_steady_free_wake.py](panel/p1_steady_free_wake.py) 与 [p1_filament_free_wake.py](panel/p1_filament_free_wake.py) 已完成 **L1 工程收敛**（`engineering_converged` / `converged`，含 `stop_at_engineering=True`）与 **L2 物理平衡诊断**（`balance_diagnostics` / `physical_equilibrium`）解耦，并修复 `contacts` 因早期瞬态接触永久污染后续收敛步的缺陷。
  - [Web 求解与界面](tools/web/solve_runner.py) 已启用 `stop_at_engineering=True`，分栏展示工程收敛状态与物理平衡诊断，并正常渲染 3D Cp/尾迹结果及面元法向敏感性云图。
- **文档与仓库清理**：移除 `docs/archive/`、`docs/reference/`、`docs/DEFECTS.md`、`docs/RETIRED_RESEARCH.md` 与历史子包协议/结果流水账文档，将现役技术文档收敛为 `docs/` 下 6 篇面向未来的核心文档；清理 `test/_tmp`、`runs/scratch*`、`runs/wt-dih` 等临时产物，`.gitignore` 忽略 `papers/` 与 `test/_tmp/*/`。

## 当前阻塞与下一步（P1 + P2-Polar 层面 A 路线）

大迎角（12°–20°）与大梢根比/密网格自由尾迹的工程化闭环，以及固定尾迹扫角提速，严格按 [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md) 顺序推进（聚焦层面 A 纯白盒数值/算法升级，暂不做黏性修正）：

1. **[x] P1-1**：原第 5 步末次回溯 8°、16° 终点真交，12°、20° 异步误报。同步二分 + 碰撞节点缩步后 8/12/16/20° 仍全部终点真交（451/448、324/321、387/384、324/320），CUDA 分别 21.23（冷）/4.20/5.95/5.34 s，原始映射 0.70–4.24c。19 项通过；其余角度与稳健性/趋势沿用下方基线。
2. **[x] P1-2**：`python -m tools.wake_step_study --case arc --out verification/concept_sweep/arclength.json`：224 面 stream CUDA 8/8 零接触，27.59 s 含冷启动；20° 14→8 步、3.72→2.73 s，ΔCL 4.04e−6。五步漂移 CL/CD ≤5.67e−6/1.99e−6。20° 6→10 格 ΔCL/CD +.09316/+.03137，翻对角 −21.22 counts；stream 后翼 CL/整机 CM_y 相对来流固定初值 −.01395/+.01500。35 项通过。
3. **[x] P1-3**：`python -m tools.wake_core_study --case all --out verification/concept_sweep/core.json`：CUDA taper10 1020 面 8/8，30.77 s，20° 7.83 s；dense 20° 9 步，五步 CL/CD 漂移 2.11e−7/1.70e−7，6→10 格 ΔCL/CD +.09267/+.03126，双剖分平均翻面差 <1e−8 counts。相对来流固定基准后翼 CL −.01328，CM_y +.01197。20° 三核弥散均过、常核均未过；47 通过 1 跳过。
4. **[x] P1-4**：CUDA 六模型 46/48（95.83%），宏观通过；串列翼 16°、20° 均为 ridge_1:0 与 ridge_0:48 终点真交。CRM 约束过渡 screen/design 8/8、64.38/159.02 s，20° 加密 ΔCL +.04376，后翼相对固定 ΔCL −.00037/−.00011，ΔCM_y −.0336/−.0382。串列翼 12° 后翼 −.0564，ΔCM_y +.10885。两组 VSPAERO 对照与复现见 docs/VALIDATION.md。非宏观 713 过、8 跳过，两处旧断言已修订并复测通过。
5. **[ ] P2-Polar**：固定尾迹多迎角极曲线复用单次算子装配、Cholesky/QR 预分解与上一迎角 $\gamma$ 热启动，接入 CLI 与 Web 扫角。

### 本阶段冻结范围

未经明确指令，暂停投入工时于：黏性边界层/失速修正与黑盒 ML 代理、二维钝后缘变分环量（Taha / `base_pressure`）、全势流 P2（`potential/`/`volume/`）、高容差（`1e-9`）自由尾迹全耦合隐式伴随。

## 最新验证基线

- [P1-1 复现](tools/wake_step_study.py) 与 [数据](verification/concept_sweep/wake_step.json)：指定两文件 18 项通过。CUDA，−5/0/2/4/8/12/16/20° 材料边 L1：352 面双翼 8/8（38.93 s 含冷启动），1020 面梯形翼 4/8（58.98 s）；指定点 2/4。固定展向对照另计，梯形翼 8° 起四个受阻点均过 L1。
- 首次 L1 后再走 5 步，含对照最大 CL/CD 漂移 3.44e−5/9.03e−6。双翼 20° 展向 6→10 格 ΔCL +0.09181、ΔCD +0.03099；密网格外条带对角线翻转 ΔCD −8.21 counts。密网格自由相对固定后翼 CL −0.02230，整机 CM_y +0.00219，与粗网格同向。没有同几何 VSPAERO/Euler 趋势验证；显式核半径留给 P1-3。

- 环境：`C:/Users/zyx20/anaconda3/envs/myml/python.exe`（Python 3.13 + PyTorch cu132 + NumPy/SciPy + Gmsh；单线程 BLAS/OMP/MKL）。
- 全量非宏观测试：`python -m pytest -q -p no:cacheprovider --strict-markers -m "not macro" test` → **707 passed, 8 skipped, 22 deselected（macro）**，耗时 275.82 s（0 失败）。
- 20° 双翼自由尾迹工程收敛冒烟（`biplane(6, 8)`，`transport="edge"`，`stop_at_engineering=True`，CUDA）：第 14 步提前停机（8.81 s），`converged=True`、`engineering_converged=True`、`physical_equilibrium=False`；`CL=1.740616`（4 步极差 `2.58e-5`）、`CD_pressure=0.408308`（极差 `5.04e-6`）、`CM_y=-0.645767`（极差 `1.67e-5`）；L2 诊断 `area_normal_slip_rms=0.0391`（归一化 `0.0224`）、`area_cp_jump_rms=0.0496`（归一化 `0.0285`）。
- 前端语法检查：`node --check tools/web/static/app.js` 通过。

## 文档入口

| 文档 | 内容 |
|---|---|
| [AGENTS.md](AGENTS.md) | 协作规范、单一环境与工程优先准则 |
| [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md) | **P1 大迎角自由尾迹任务清单与 Astra 交接协议** |
| [docs/MODEL.md](docs/MODEL.md) | 数学模型、P1 离散、Kutta 闭合、力与 Trefftz、尾迹三轴架构、可微链 |
| [docs/NUMERICS.md](docs/NUMERICS.md) | 算子装配、非线性求解器、灾变门、反传内存、L1/L2 双层收敛判据 |
| [docs/INTERFACE.md](docs/INTERFACE.md) | 目录职责、生产调用链、自动外壁/放样/VJP 接口、字段与异常契约 |
| [docs/VALIDATION.md](docs/VALIDATION.md) | 微观/宏观测试、解析标模、概念扫角与 VSPAERO/Euler 对照入口 |
| [tools/web/README.md](tools/web/README.md) | 本地浏览器工作台使用与 API 说明 |
