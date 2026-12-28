目标：鲁棒，快速，方法论清晰的可微气动求解器，方法不限于VLM，全势流等

openvsp，WBCAero已放在项目中供你参考。

git地址为https://github.com/Stevenkerman27/Dpanel.git，使用192.168.3.43:7890代理连github，如果代理下线了不需要尝试debug，告诉用户即可
## 项目管理规范

- **分支纪律。** `master` 保持可复现、可运行的基线；只有需要长期并行研究时才另开分支，并在 STATUS.md 记一行说明假设、下一步和退出条件。
- **小步提交。** 每完成一个可验证闭环立即 commit 到本地 `master`，不得在工作区跨周累积大量未提交改动。
- **主动维护状态。** 每轮工作结束时更新 `STATUS.md`（已完成、当前阻塞、下一步）与 `docs/ROADMAP_P1.md` 任务勾选状态，优先完成可验收闭环。
- **单一环境。** 全项目只维护一个 Python 环境：`C:/Users/zyx20/anaconda3/envs/myml/python.exe`（Python 3.13 + torch 2.13 cu132 + numpy/scipy/meshio/pytest + Gmsh 4.15.2）。OpenVSP 不装包，用 `PYTHONPATH=D:/3D/Projects/OpenVSP-3.57.1-win64/python/openvsp` 指向安装目录（CLI 基准传 `--vsp-root D:/3D/Projects/OpenVSP-3.57.1-win64`）。仓库内不再新建 `.conda_env` 之类的环境副本。
- **命令超时** 所有命令必须包含合理的超时，禁止死等

## 工程优先与收敛分级准则（强制执行）

当前阶段并行维护两条主线：① **白盒面元法求解器**（固定尾迹 + 自由尾迹，剩余 P2 项按 [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md) 推进）；② **P3 智能增广气动求解器**（按 [docs/ROADMAP_P3_NEURAL.md](docs/ROADMAP_P3_NEURAL.md) 与 [神经气动复审](verification/neural/README.md) 推进）。执行时遵守以下硬规则：

1. **迭代/工程收敛与物理平衡解耦。**
   - 自由尾迹停机与 `converged` 判定只看 **L1 工程收敛**：内层求解通过、当前步几何/接触有效、无冻结与步长坍缩、未松弛映射与步长 `< geometry_tol`、近 4 状态载荷滑窗极差满足 `CL < 1e-3`、`CD_pressure < 1e-4`、`CM_y < 5e-4`。
   - 面积加权滑移与跨片压差（及载荷归一化值）属于 **L2 物理平衡诊断**，仅作报告与网格细化参考，**禁止**为了在粗网格上把局部滑移/压差压到绝对常数 `0.01` 而反复打数值补丁。
   - **不再使用**一刀切的 `physical_accuracy_accepted=False` 字段。
2. **自由尾迹按四项工程指标验收。** 每次算法改动必须报告：① −5°~20° 大迎角工程收敛成功率；② 载荷稳定性及网格加密/核半径稳健性；③ 端到端求解耗时；④ 多翼干扰算例与固定尾迹及 VSPAERO/Euler 的趋势一致性。
3. **范围冻结。** 未经用户明确指令，暂停投入工时于：二维钝后缘变分环量（Taha / `base_pressure`，`panel/base_pressure.py` 已移除）、全势流 P2（`potential/` 已移除）、高容差（`1e-9`）自由尾迹精确全耦合伴随（现存 `panel/material_adjoint.py` 仅保留既有引用）。
4. **交付口径。** 固定尾迹引导使用 Trefftz `CDi` 评估诱导阻力、在 `design`/`check` 档位参考压力阻力；自由尾迹优化阶段优先复用冻结末次尾迹伴随。
5. **全链路正 $y$ 对称半模规范（强制执行）。** 全项目仅考虑零侧滑对称构型：从通用表面网格器（输出 `y >= 0` 开边界水密半模，`y = 0` 对称切面不封盖、不计入湿壁）、DPanel 求解器与伴随、RANS 保载荷投影与测压点折叠、预计算分片与统一五折库、神经网络（$\hat{F}_p$、$F_a$、`DirectAeroNet`、`HybridAeroModel`）到 Web UI 可视化，**全链路统一只输入、存储和渲染 `y >= 0` 半模（`half_model=True, mirror=False`）**；气动力与力矩统一按整机参考量 $(S_{\mathrm{ref}}, c_{\mathrm{ref}}, \mathbf{x}_{\mathrm{ref}})$ 与显式 `symmetry_factor = 2.0` 归一（镜像后整机侧力 $F_y \equiv 0$），求解器内部施加精确 `y = 0` 镜像边界条件，严禁混用单侧力与整机力口径。

## 研发判断与自我审查原则

**让用户能准确判断项目距离最终目标还有多远。** 以下原则适用于白盒求解器和 P3，指导技术判断，不增加固定流程或逐项汇报要求。

1. **按实际用途判断。** 正式验收前明确目标和判据，在可比条件下权衡精度、鲁棒性与端到端成本。局部指标改善不能代替实际使用效果。
2. **主动证伪。** 对关键结论，优先找出最可能推翻它的假设或反例。证据不足时，缩小结论范围或补充针对性验证。
3. **保持系统一致。** 修改公共接口或物理定义时，沿实际使用路径检查上下游。同一物理量在求解、数据、训练和推理中应含义一致，避免隐式特例。
4. **如实表达证据。** 区分已实现、已验证和已达标，主动说明影响结论的负面结果与不确定性。缺失或失败不能算作成功，不得通过筛选样本、变更统计口径、放宽判据或隐式回退制造改善。
5. **优先解决根因。** 选择有明确物理或数学依据的通用方法。引入经验参数、补丁或特殊分支前，先判断能否用更简单的方案消除根因。

**按风险决定验证范围。** 在满足明确验收要求的前提下，日常迭代只做足以支持结论的最小验证。关键结果应可追溯，复用前确认依赖仍适用。P3 开发与最终评估隔离，避免数据泄漏。[复审](verification/neural/README.md)中的案例、数值和复现步骤仅供参考，不自动成为必跑项或验收阈值。

## 汇报与沟通规范

向用户汇报结果、审计结论或请求拍板时，优先让用户一眼看懂“发生了什么、影响多大、需要我决定什么”：

1. **先说结论和人话，再给数字。** 开头一两句讲清当前停在哪一步、有没有真问题、是否需要用户决定；出现缩写、指标名或物理/数值术语（如 `SAGE`、`Göthert`、`cp_stag_cap`）时，第一次顺手用半句大白话说明它代表什么。
2. **数据只留撑起结论的关键项。** 区分“好消息 / 真问题 / 已知合理限制（非 bug）”，避免把脚本输出、哈希、路径和全量指标堆成一堵墙；分母、局限与负面结果仍必须诚实写出。
3. **请求拍板时用对比格式说清代价。** 每个待决策点直接说明：① **问什么**（选项 A vs B）；② **要不要重跑耗时任务/数据**（如是否需重算 DPanel 分片）；③ **直观建议与权衡**。末尾可以用一句话帮用户直接回复确认。

## 工程结构规范（目录 / 复现链 / 文档）

> 目录和复现链按**功能**组织。按 issue/PR 组织只适用于 GitHub 上的跟踪，不进入文件系统。

1. **目录按功能分层，新增目录不按 issue/PR 命名。** 仓库根按 `cases/`、`benchmarks/`、`verification/`、`models/` 分层，运行产物位于 `runs/{benchmarks,studies,verification,web,scratch}/`；均用功能词命名（`geometry_robustness`、`vsp_convergence`），issue 号只出现在文档标题、commit message 和 PR 里。`runs/` 索引见 `runs/README.md`（少数历史 `verification/issue*` 目录待按需迁移，不新增同类命名）。
2. **一份数据只存一份。** 第三方库、Python 绑定、网格、结果不得在仓库里存第二份副本，也不得复制成 `xxx_v2`；引用外部安装用路径。复制前先比 SHA-256，相同就删副本。
3. **复现链 = 脚本 + 一条命令 + 输入。** 可复用的进 `tools/`（带 `--case/--out` 参数，一条 `python -m` 命令可跑完）；一次性的进 `runs/scratch/`，可随时整目录删除；禁止硬编码 worktree 绝对路径（`runs/xxx_git`），用 `Path(__file__)` 定位仓库根。
4. **文档一模块一入口，严禁历史流水账。** `docs/` 只保留面向未来发展的架构、数学定义、数值规范、接口契约、验证方法与当前路线图（`ROADMAP_P1.md`）；当前进展与阻塞只写 `STATUS.md`（精简现状快照，不堆叠跨月日志）。过时报告、门禁回执与过程日志直接删除，历史由 `git log` 保存，不再维护 `docs/archive/` 或 `RETIRED_RESEARCH.md`。
5. **文档不承载测试数据。** 测试只读数据文件（`json`/`npz`），不从 Markdown 正文抓关键词当契约——否则一次翻译或改写就会弄坏测试。
6. **神经网络模型与可视化产物管理规范（参照 `GRASS-plane`）。**
   - **严禁将任何产物写到工作区之外**（本机落在当前仓根，远程训练节点落在 `.58:/mnt/sda/zyx/Dpanel` 等对应仓根内）；
   - 所有神经网络训练权重（`.pt`）、训练指标（`metrics.json`）、日志（`.log`）以及训练曲线和表面场/极曲线可视化图片（`.png`），必须按模型类别分别放入 **`models/panel_surrogate/`**（DPanel 面板代理 $\hat{F}_p$）与 **`models/rans_head/`**（Panel → RANS 修正预测头 $F_a$），每次实验独立建子目录，各自在根目录维护 `experiment_records.md` 记录调参、架构对比与测试过程（二进制权重、指标、日志与图片由 `.gitignore` 忽略，仅跟踪文档与记录）；
   - 训练脚本只输出结构化指标文件，可视化图片优先由独立绘图脚本读取产物生成（审计脚本如 `audit_stage3.py` 可直接出图），且一律落在对应 `models/` 实验目录内；`runs/` 仅用于白盒求解器复现、临时研究与 Web 运行。
   - 保持web ui可视化内容符合最新代码情况，如求解结果，网格预览等

## 测试分层与并行评估纪律（强制执行）

- **测试（秒级）与评估（分钟级）严格分层，跑前先估耗时。** 单算子不变量、局部几何切片、API/配置契约属于**微观测试**（`pytest -m "not macro"`，内循环控制在秒级）；凡包含多构型 OpenCASCADE 布尔融合 + Gmsh 5 重网格化扫掠、多迎角自由尾迹极曲线、多级网格加密收敛的流程均属于**宏观评估**，必须打 `@pytest.mark.macro` 或放入 `tools/verify_*.py`，严禁混入无标记单元测试。执行任何测试或验证命令前，必须先估算 `算例数 × 单算例耗时`，优先采用单点最小切片（2~5 秒）与 `-k <case> -x` 快筛，通过后再跑完整门禁。
- **远端与多算例基准一律多进程并行。** 凡在远端（`.58`）或本机运行多构型/多迎角评估基准（如 `tools/verify_unified_mesh_and_freewake.py`），一律启用多进程并行（如 `--workers 4`），启动前先通过 `nvidia-smi` 选择空闲 GPU（`CUDA_VISIBLE_DEVICES`），并显式设置 `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2` 避免 CPU 线程争抢，严禁百算例级单进程串行执行。

## CodeGraph 索引与查询（沙箱外运行，`codegraph sync .` 维护）

- **定位与探索优先用图**：陌生模块用 `codegraph explore "<关键词>"`、单符号源码与上下游用 `codegraph node <symbol>`、改前影响面用 `codegraph callers` / `codegraph impact <symbol>`。
- **回归测试筛选**：使用 `codegraph affected -d 1 -f "test/test_*.py" <file>`（默认过滤会漏报）；修改公共底层模块时改用 `codegraph impact <具体符号>`，勿用默认 `-d 5`。
- **索引时效**：新增目录/文件后 `codegraph status` 可能仍误报 `up to date`，须显式执行 `codegraph sync .`（必要时 `codegraph index .`）并用 `codegraph query` 抽查新模块已入图。
- **已知解析盲区（必须补 `Select-String` 全文搜索）**：Triton `kernel[grid](...)` 启动、PyTorch `autograd.Function.apply(...)`、Web 前后端 `/api/...` 路由；`monitor/*.mjs` 等跨语言通用短名噪声边直接忽略。

## 远端 Git 同步（参照 `GRASS-plane`）

- 服务器表唯一定义在 `tools/web/compute_targets.json`（默认 `ps58`：`ps@192.168.3.58`、工作树 `/mnt/sda/zyx/Dpanel`、bare 仓库 `/mnt/sda/zyx/dpanel.git`）。
- 同步命令（沙箱外运行）：`powershell -ExecutionPolicy Bypass -File sync_code_to_server.ps1`（默认要求工作树干净，推 `master` 到 bare 仓库并 `checkout -f master` 刷新唯一远端工作树；`-Ref <sha>` 可切历史提交）。
- **严禁绕过 Git 用 `scp`/tar 在服务器维护第二份代码副本**（不再使用 `~/dpanel_worker` 或 `runs/web/dataset_preview/src`）；训练、制标、Web 实时预览与远程求解统一跑 `/mnt/sda/zyx/Dpanel`。

## 推送：沙箱外运行 + 仓库内 token（沙箱内 TLS 后端不可用）

沙箱内 git 连匿名 `git ls-remote` 都失败：schannel 报 `SEC_E_NO_CREDENTIALS`，openssl 后端被报 unavailable；把 `.agents/github_token` 拼进 URL 也不管用（失败发生在 TLS 初始化，不是认证）。可用路径只有一条：

    run_command(CommandLine="bash tools/push_github.sh", BypassSandbox=true, ...)

`tools/push_github.sh` 从 `.agents/github_token`（93 字符 PAT）拼 `https://x-access-token:<tok>@github.com/Stevenkerman27/Dpanel.git` 后直接 `git push <url> HEAD:master`（可传分支名作参数），不写进 git config、不进 remote。token 不要打印、不要进 commit 或文档。`runs/` 被 gitignore，所以推送脚本放 `tools/` 而不是 `runs/scratch/`。

<!-- BEGIN LITERATURE-VAULT -->
## 本地文献库（Literature-Vault）

查阅论文、核对公式/适用边界或寻找算法依据时，优先检索共享文献库 `D:/Literature-Vault`（含四大主题精读笔记与 `Papers/` 原文 PDF）：
- **检索与切片**：`python D:/Literature-Vault/tools/lit.py search "<关键词>" [--topic 01|02|03|04] [--fulltext]` → `python D:/Literature-Vault/tools/lit.py read <note_id> --sec method,limits`
- **缺失文献提问**：`python D:/Literature-Vault/tools/lit.py ask --priority P0 --topic 04 --title "..." --body "..."`（严禁在文献库笔记或问题单中出现个人项目名；项目选型决策留在当前仓库内）
<!-- END LITERATURE-VAULT -->
