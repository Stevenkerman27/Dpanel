目标：鲁棒，快速，方法论清晰的可微气动求解器，方法不限于VLM，全势流等

openvsp，WBCAero已放在项目中供你参考。

git地址为https://github.com/Stevenkerman27/Dpanel.git，使用192.168.3.43:7890代理连github，如果代理下线了不需要尝试debug，告诉用户即可

## 项目管理规范

- **分支纪律。** `master` 保持可复现、可运行的基线；只有需要长期并行研究时才另开分支，并在 STATUS.md 记一行说明假设、下一步和退出条件。
- **小步提交。** 每完成一个可验证闭环立即 commit 到本地 `master`，不得在工作区跨周累积大量未提交改动。
- **主动维护状态。** 每轮工作结束时更新 `STATUS.md`（已完成、当前阻塞、下一步）与 `docs/ROADMAP_P1.md` 任务勾选状态，优先完成可验收闭环。
- **单一环境。** 全项目只维护一个 Python 环境：`C:/Users/zyx20/anaconda3/envs/myml/python.exe`（Python 3.13 + torch 2.13 cu132 + numpy/scipy/meshio/pytest + Gmsh 4.15.2）。OpenVSP 不装包，用 `PYTHONPATH=D:/3D/Projects/OpenVSP-3.57.1-win64/python/openvsp` 指向安装目录（CLI 基准传 `--vsp-root D:/3D/Projects/OpenVSP-3.57.1-win64`）。仓库内不再新建 `.conda_env` 之类的环境副本。

## 工程优先与收敛分级准则（强制执行）

当前阶段核心目标是**高效、鲁棒、工程可用的面元法气动求解器（固定尾迹 + 自由尾迹两条主线）**。所有后续开发严格按 [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md) 顺序推进，并遵守以下硬规则：

1. **迭代/工程收敛与物理平衡解耦。**
   - 自由尾迹停机与 `converged` 判定只看 **L1 工程收敛**：内层求解通过、当前步几何/接触有效、无冻结与步长坍缩、未松弛映射与步长 `< geometry_tol`、近 4 状态载荷滑窗极差满足 `CL < 1e-3`、`CD_pressure < 1e-4`、`CM_y < 5e-4`。
   - 面积加权滑移与跨片压差（及载荷归一化值）属于 **L2 物理平衡诊断**，仅作报告与网格细化参考，**禁止**为了在粗网格上把局部滑移/压差压到绝对常数 `0.01` 而反复打数值补丁。
   - **不再使用**一刀切的 `physical_accuracy_accepted=False` 字段。
2. **自由尾迹按四项工程指标验收。** 每次算法改动必须报告：① −5°~20° 大迎角工程收敛成功率；② 载荷稳定性及网格加密/核半径稳健性；③ 端到端求解耗时；④ 多翼干扰算例与固定尾迹及 VSPAERO/Euler 的趋势一致性。
3. **范围冻结。** 未经用户明确指令，暂停投入工时于：二维钝后缘变分环量（Taha / `base_pressure`）、全势流 P2（`potential/`）、高容差（`1e-9`）自由尾迹精确全耦合伴随。
4. **交付口径。** 固定尾迹引导使用 Trefftz `CDi` 评估诱导阻力、在 `design`/`check` 档位参考压力阻力；自由尾迹优化阶段优先复用冻结末次尾迹伴随。


## P3 实验与验收建议规范

适用于面元标签、神经训练、评估和推理。具体反例与复现入口见 [神经气动复审](verification/neural/README.md)。

1. **先定义通过条件，再看结果。** 预先写明物理量、单位与参考量、适用域、原始样本集合、划分、主指标、阈值及基线。分别标记“已运行 / 有效 / 达标 / 未验证”。只勾选有证据的子任务；改变物理有效性门槛时同输入对照新旧规则，单列新增放行样本并补齐四项工程核验。
2. **缺证据不算成功。** 固定尾迹检查内层接受状态与适用的 Kutta 判据，自由尾迹沿用 L1 和有效终态；训练、重算、重剖分和导数审计共用判定。分开标记面元、RANS 各观测和梯度是否有效；失败面元不抹除合法 RANS 标签。缺失指标用 null + 有效数 + 原因，禁用默认成功和零误差；必需监督为空时中止对应训练或选模。
3. **续跑验证内容与依赖。** 清单绑定数据集、几何与网格内容、工况、参考系、标签、求解器/投影版本、配置、划分和父权重哈希。读取时核对清单与分片、样本唯一性和字段覆盖；异常中断可恢复或显式拒绝。禁止仅凭名称、文件存在或完成标记跳过；同名改输入、换教师、缺分片和补开 VJP 要有反例。
4. **隔离选型、校准和最终评估。** 先按几何实体划分，核对实际样本集合和跨集重复。开发入口默认不读官方 test；选模、标定和阈值确定后单独运行最终评估，记录已访问子集和模型签名，重评另存并注明原因。看过结果再调参，不再称原集为独立盲测。
5. **沿真实入口核验。** 修复至少覆盖一个原本会失败的输入和一个正常对照，贯穿写入、读取、拼批、训练或推理、保存恢复及报告中受影响的环节。比较在线与缓存、普通与可微、单例与混批；检查面/顶点顺序、部件、掩码和单位。真实测点与从致密场模拟抽点分别测试；改动有效标签应影响对应损失，缺失标签不得影响结果。
6. **按用途报告风险。** 原始分母、各路线可用集、共同配对集分别列数。分工况报告载荷、壁面场、尾部误差、告警覆盖、接受组风险、超差漏报及含回退成本。比较性能用相同设备、任务、批量、正式权重和护栏。区分网络自差分、冻结尾迹教师一致性、独立高保真改型验证；不得把前两项称为 RANS 梯度验收。

## 工程结构规范（目录 / 复现链 / 文档）

> 目录和复现链按**功能**组织。按 issue/PR 组织只适用于 GitHub 上的跟踪，不进入文件系统。

1. **目录按功能分层，不按 issue/PR 命名。** 证据、算例、基准分放在 `cases/`、`benchmarks/`、`studies/`、`verification/`、`scratch/`，用功能词命名（`geometry_robustness`、`vsp_convergence`）；issue 号只出现在文档标题、commit message 和 PR 里。对应的人读索引是 `runs/README.md`。
2. **一份数据只存一份。** 第三方库、Python 绑定、网格、结果不得在仓库里存第二份副本，也不得复制成 `xxx_v2`；引用外部安装用路径。复制前先比 SHA-256，相同就删副本。
3. **复现链 = 脚本 + 一条命令 + 输入。** 可复用的进 `tools/`（带 `--case/--out` 参数，一条 `python -m` 命令可跑完）；一次性的进 `runs/scratch/`，可随时整目录删除；禁止硬编码 worktree 绝对路径（`runs/xxx_git`），用 `Path(__file__)` 定位仓库根。
4. **文档一模块一入口，严禁历史流水账。** `docs/` 只保留面向未来发展的架构、数学定义、数值规范、接口契约、验证方法与当前路线图（`ROADMAP_P1.md`）；当前进展与阻塞只写 `STATUS.md`（精简现状快照，不堆叠跨月日志）。过时报告、门禁回执与过程日志直接删除，历史由 `git log` 保存，不再维护 `docs/archive/` 或 `RETIRED_RESEARCH.md`。
5. **文档不承载测试数据。** 测试只读数据文件（`json`/`npz`），不从 Markdown 正文抓关键词当契约——否则一次翻译或改写就会弄坏测试。
6. **神经网络模型与可视化产物管理规范（参照 `GRASS-plane`）。**
   - **严禁将任何产物写到工作区之外**；
   - 所有神经网络训练权重（`.pt`）、训练指标（`metrics.json`）、日志（`.log`）以及训练曲线和表面场/极曲线可视化图片（`.png`），必须按模型类别分别放入 **`models/panel_surrogate/`**（DPanel 面板代理 $\hat{F}_p$）与 **`models/rans_head/`**（Panel → RANS 修正预测头 $F_a$），每次实验独立建子目录，各自在根目录维护 `experiment_records.md` 记录调参、架构对比与测试过程（二进制权重、指标、日志与图片由 `.gitignore` 忽略，仅跟踪文档与记录）；
   - 训练脚本只输出结构化指标文件，可视化图片由绘图脚本读取产物生成并落在对应 `models/` 实验目录内；`runs/` 仅用于白盒求解器复现、临时研究与 Web 运行。

## 工具使用约定（省 token、省时间）

在一个 `run_command` 里做完「量 → 做 → 验 → 只打印结论」四件事，不要拆成四次模型往返。

**判据：这一步的结论会不会改变我下一步做什么？**
- 不会 → 合并进上一步。
- 会（要分支、要用户拍板、要换方案）→ 才拆成两步。

1. 单步同步命令时间控制在 60–90 秒内，超了转后台任务（见下）。
2. 每个 `run_command` 只打印下一步真正需要的（一行结论 + 必要 id/路径），不要整段回传清单——它会被下一轮重新重读。
3. 写操作先用一条命令验证前置条件（存在性、大小、git 状态），验证与改动可放同一个 `run_command`，验证失败要提前退出。
4. 先以默认沙箱（`BypassSandbox: false`）执行；仅对确需访问沙箱外路径/网络或权限受限的外部程序（如 `myml` Python、`codegraph`、远程推送）切至 `BypassSandbox: true`。

### CodeGraph 索引与查询（沙箱外运行，`codegraph sync .` 维护）

- **定位与探索优先用图**：陌生模块用 `codegraph explore "<关键词>"`、单符号源码与上下游用 `codegraph node <symbol>`、改前影响面用 `codegraph callers` / `codegraph impact <symbol>`。
- **回归测试筛选**：使用 `codegraph affected -d 1 -f "test/test_*.py" <file>`（默认过滤会漏报）；修改公共底层模块时改用 `codegraph impact <具体符号>`，勿用默认 `-d 5`。
- **已知解析盲区（必须补 `Select-String` 全文搜索）**：Triton `kernel[grid](...)` 启动、PyTorch `autograd.Function.apply(...)`、Web 前后端 `/api/...` 路由；`monitor/*.mjs` 等跨语言通用短名噪声边直接忽略。

### 长任务：后台运行与事件唤醒，禁止轮询死等

1. 耗时较长的命令通过 `WaitMsBeforeAsync` 异步后台执行并设置 `NotificationTimeoutSeconds`，后台服务使用 `IsDaemon: true`；发起后可继续独立工作或结束当前轮次，等待系统自动唤醒通知。
2. 禁止用 shell `sleep` 定时，也不要反复调用 `manage_task(status)` 轮询。
3. 要看进度的：让作业把日志写进文件，需要时读取日志尾部。

### 推送：沙箱外运行 + 仓库内 token（沙箱内 TLS 后端不可用）

沙箱内 git 连匿名 `git ls-remote` 都失败：schannel 报 `SEC_E_NO_CREDENTIALS`，openssl 后端被报 unavailable；把 `.agents/github_token` 拼进 URL 也不管用（失败发生在 TLS 初始化，不是认证）。可用路径只有一条：

    run_command(CommandLine="bash tools/push_github.sh", BypassSandbox=true, ...)

`tools/push_github.sh` 从 `.agents/github_token`（93 字符 PAT）拼 `https://x-access-token:<tok>@github.com/Stevenkerman27/Dpanel.git` 后直接 `git push <url> HEAD:master`（可传分支名作参数），不写进 git config、不进 remote。token 不要打印、不要进 commit 或文档。`runs/` 被 gitignore，所以推送脚本放 `tools/` 而不是 `runs/scratch/`。

