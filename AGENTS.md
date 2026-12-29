目标：鲁棒、快速、方法论清晰的可微面元法气动求解器。这是研究项目允许犯错，放开手去干，核心是把这个框架摸索出来，不要怕搞坏代码 as long as you use git properly。

openvsp、WBCAero 已放在项目中供参考。

GitHub 远端：`https://github.com/Stevenkerman27/Dpanel.git`（代理 `192.168.3.43:7890`；代理下线时直接告诉用户，无需 debug）。

## 工作姿态与协作纪律

- **自治推进。** 常规实现、查证与可逆小重构直接动手，不为显而易见的选择停下请示；仅在改变物理口径、公共契约、数据隔离或启动数分钟以上长跑前对齐。删除退役代码或旧兼容分支时直接清理，不保留死 fallback。
- **分支与提交。** `master` 保持可运行基线；长期并行研究才另开分支并在 `STATUS.md` 记一行（假设 / 下一步 / 退出条件）。每完成一个可验证闭环立即 commit 到本地 `master`。
- **同步状态。** 每轮结束更新 `STATUS.md`（精简现状快照）与相关 `docs/ROADMAP_*.md` 勾选状态。
- **单一环境。** 全项目唯一 Python 环境：`C:/Users/zyx20/anaconda3/envs/myml/python.exe`（Python 3.13 + torch 2.13 cu132 + Gmsh）。OpenVSP 不装包，通过 `PYTHONPATH=D:/3D/Projects/OpenVSP-3.57.1-win64/python/openvsp` 引用（CLI 传 `--vsp-root D:/3D/Projects/OpenVSP-3.57.1-win64`）。禁止在仓内新建环境副本。

## 项目硬不变量（唯一总表见 [docs/README.md](docs/README.md)）

- **主线与数据基线。** **Track 1**（白盒固定尾迹）与 **Track 2**（白盒自由尾迹）均为 DPanel 白盒求解器；`panel/neural/` 神经网络模块独立于二者之外，训练与制标基线**锁死 Track 1 固定尾迹**（唯一特征契约 `v5`）。不再使用 `Track 3` 编号。
- **正 $y$ 对称半模（强制）。** 全项目仅考虑零侧滑对称构型：从表面网格器（`y >= 0` 开边界水密半模，`y = 0` 不封盖不计湿壁）、DPanel 求解器与伴随、RANS 保载荷投影、预计算分片、神经网络到 Web UI，统一只输入、存储和渲染 `y >= 0` 半模（`half_model=True, mirror=False`）；力与力矩按整机参考量 $(S_{\mathrm{ref}}, c_{\mathrm{ref}}, \mathbf{x}_{\mathrm{ref}})$ 与显式 `symmetry_factor = 2.0` 归一（$F_y \equiv 0$），求解器内部施加精确 `y = 0` 镜像边界。
- **收敛与交付口径。** Track 2 自由尾迹停机只看 **L1 工程收敛**，L2 物理平衡诊断仅作报告（细则见 [docs/NUMERICS.md](docs/NUMERICS.md#双层收敛解耦规则强制)）；固定尾迹诱导阻力以 Trefftz `CDi` 为主口径、`design`/`check` 档参考压力阻力；自由尾迹优化优先复用冻结尾迹伴随。
- **范围冻结。** 未经用户明确指令，不投入工时于：二维钝后缘变分环量（Taha）、全势流 P2、高容差（`1e-9`）自由尾迹全耦合伴随。

## 目录、复现链与产物管理

- **按功能分层，一份数据只存一份。** 仓根按 `cases/`、`benchmarks/`、`verification/`、`models/` 分层，运行产物入 `runs/{benchmarks,studies,verification,web,scratch}/`；新增目录不用 issue/PR 命名。可复用脚本放 `tools/`（`python -m` 一条命令复现，用 `Path(__file__)` 定位仓根），一次性脚本放 `runs/scratch/`。
- **文档 DRY，测试不绑正文。** `docs/` 只放架构、公式、契约与路线图；现状快照只写 `STATUS.md`，历史靠 `git log`。测试只读代码或 `json`/`npz`。
- **模型产物规范。** 严禁将产物写到工作区外（远端落在 `/mnt/sda/zyx/Dpanel` 内）。权重（`.pt`）、指标（`metrics.json`）、日志（`.log`）与图片（`.png`）分别放 `models/panel_surrogate/` 与 `models/rans_head/`（每次实验独立子目录，各自维护 `experiment_records.md`）；二进制/图片由 `.gitignore` 忽略。Web UI 预览与求解保持对齐最新代码。

## 测试分层与并行评估

- **微观与宏观分层。** 单算子、局部几何与接口契约属微观测试（`pytest -m "not macro"`）；多构型建网扫掠、多迎角自由尾迹、多级加密收敛必须打 `@pytest.mark.macro` 或放 `tools/verify_*.py`。跑前先估 `算例数 × 单算例耗时`，优先单点快筛与 `-k <case> -x`。
- **多算例基准一律并行。** 启动前用 `nvidia-smi` 选空闲 GPU（`CUDA_VISIBLE_DEVICES`），传 `--workers`，并显式设 `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2`。

## 工具、远端同步与推送

- **CodeGraph（沙箱外，`codegraph sync .` 维护）。** 陌生模块用 `codegraph explore "<词>"`，查符号与影响面用 `codegraph node` / `callers` / `impact`（避免默认 `-d 5`），回归筛选用 `codegraph affected -d 1 -f "test/test_*.py" <file>`。Triton `kernel[grid]`、PyTorch `autograd.Function.apply` 与 Web `/api/...` 路由需补 `Select-String`。
- **远端同步（唯一定义在 `tools/web/compute_targets.json`）。** 沙箱外运行 `powershell -ExecutionPolicy Bypass -File sync_code_to_server.ps1`（默认要求工作树干净，推 `master` 到 `.58:/mnt/sda/zyx/dpanel.git` 并刷新 `/mnt/sda/zyx/Dpanel`）。严禁绕过 Git 用 `scp`/tar 维护第二份代码副本。
- **推送 GitHub（沙箱外，沙箱内 TLS 不可用）。** 运行 `bash tools/push_github.sh`（自动读取 `.agents/github_token`，勿打印 token、勿写进 git config/commit/文档）。

## 汇报规范

1. **先结论和人话，再给数字。** 开头一两句说清停在哪、有没有真问题、是否需拍板；术语首次出现顺手用半句白话解释。
2. **只留撑起结论的关键项。** 区分好消息 / 真问题 / 已知合理限制；分母、局限与负面结果必须诚实保留。
3. **拍板给对比。** 说明 ① 选项 A vs B；② 是否需重跑耗时任务/数据；③ 直观建议与权衡。

<!-- BEGIN LITERATURE-VAULT -->
## 本地文献库（Literature-Vault）

查阅论文、核对公式/适用边界或寻找算法依据时，优先检索共享文献库 `D:/Literature-Vault`（含四大主题精读笔记与 `Papers/` 原文 PDF）：
- **检索与切片**：`python D:/Literature-Vault/tools/lit.py search "<关键词>" [--topic 01|02|03|04] [--fulltext]` → `python D:/Literature-Vault/tools/lit.py read <note_id> --sec method,limits`
- **缺失文献提问**：`python D:/Literature-Vault/tools/lit.py ask --priority P0 --topic 04 --title "..." --body "..."`（严禁在文献库笔记或问题单中出现个人项目名；项目选型决策留在当前仓库内）
使用文献库后必须告诉用户做了什么，比如查到了什么，问了什么问题，或者文献库没什么用
<!-- END LITERATURE-VAULT -->
