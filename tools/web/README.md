# 浏览器工作台（tools/web）

本地网页版 DPanel：编辑多部件参数或加载六构型设计库 → 生成计算网格 → 固定/自由尾迹求解 → 3D 逐面 $C_p$、面元法向敏感性与展向载荷查看。本模块只是 `panel/` 的前端与子进程驱动，**不引入独立气动实现**。

## 启动

```powershell
python -m tools.web.server --port 8811   # 浏览器访问 http://127.0.0.1:8811/
```

## 工作流与界面

- **设计案例与基准对照（统一入口，只读归档 + Track 1/2 切换 + 解锁重算）**：右侧下拉整合 6 种对称设计构型、Euler/VSPAERO/P1-4/AMR/P2-Prop 共 28 项归档基准与随机 `freeass:*` 多部件构型（已随 `dpanel_solver_v7` 刷新归档场）。所有**非数据集**算例顶部显示 **`#trackSwitchRow`**，支持在线切换 **Track 1（固定尾迹 `fixed` + 最新 `v4`/`v3` RANS 修正头半模推理并镜像回映射全展对照）** 与 **Track 2（白盒自由尾迹 `free_filament` `dpanel_solver_v7`）**，推进器算例切换时保留作动盘配置。点「基于此几何新建计算」即复制为可编辑新作业。
- **视口与网格挡位展示**：**几何** / **网格** / **结果** 标签；多档网格与收敛表同时展示**挡位名、网格大小（`chord×span` 与中位边长 $\bar{h}$）和壁面/尾迹面数**。
- **求解器配置**：固定尾迹、稳态自由尾迹（面片）或稳态自由尾迹（涡线），统一采用 P1 Galerkin 弱壁面、`pressure`（默认）或 `potential_jump` 闭合、`area` 后缘恢复；支持本机 CPU / CUDA 与远程 GPU 设备选择与刷新。
- **双层自由尾迹状态**：结果表分栏显示**工程收敛**（L1：载荷滑窗稳定 + 映射收口 + 当前步几何有效，开启 `stop_at_engineering=True`）与**物理平衡（诊断）**（L2：面积加权滑移与跨片压差，不阻塞收敛与 3D 结果展示）。
- **面元法向敏感性**：勾选后输出全机 `CL` 和压力 `CD` 对逐面外法向位移的一阶导数云图；自由模式冻结末次尾迹。
- **运行历史**：顶栏下拉框自动列出 `runs/web/<时间戳>-<hex6>/` 完整记录，点击即恢复几何、网格、结果与日志。

## 新网格预览与对照

在 Web UI 右侧打开「新网格预览与对照」，可直接选择已验证的 BlendedNet 和解析构型样例。也可先点「生成几何」，再点「预览当前几何的新网格」。当前几何从 STEP 体的融合外壳高精度采样；后续网格划分只接收外壁三角面和面数预算。

样例取自 `runs/studies/unified_mesh/{inspect,web_inspection}/`。可用 `tools.verify_contour_skin --inspection-dir <目录>` 导出实际半模，或手动选取其它对照 JSON。同一几何切换网格保持当前视角和缩放。选择「当前任务网格」返回原任务；预览不会换掉任务的计算网格。

## 子进程架构

每个耗时阶段在独立子进程执行（规避 Gmsh 主线程信号限制，stdout 增量写入 `*.log`）：

| 步骤 | 执行模块 | 主要产物（`runs/web/<job>/`） |
|---|---|---|
| 建体 | `tools.web.step_builder`（Gmsh + OCC） | `wing.step`、`body.step`、`trailing_edge.json`、`build.json` |
| 网格 | 无机身 GRASS：`tools.web.grass_mesh_runner`；CAD/机身：`panel.cad_half` | `mesh/surface.json`、`mesh.log` |
| 求解 | `tools.web.solve_runner`（P1 Galerkin；旧 P0 仅限 CLI `--wall-formulation p0`） | `summary.json`、`job.log` |
| 梯度 | `tools.web.grass_runner`（单翼固定拓扑 GRASS 网格） | `grass_result.json`、`grass.log` |

## 几何硬约束（修改前须知）

1. **三维后缘与 `+z` 图面尾迹**：`validate_te_polyline` 允许任意三维折线（支持上反角），要求点有限、相邻点相异、$y$ 严格递增，尾迹法向 $z > 0$。
2. **放样必须 ruled + 两段 B 样条**：平滑放样会偏离声明后缘折线导致 `validate_declared_te` 失败；每个剖面用上下两条 B 样条（LE→TE、TE→LE）以保持尖锐后缘并避免千面 OCC 退化。
3. **后缘分岸按绕向判定**：`panel/half_surface_mesh.py` 按后缘边展向绕向区分上下岸，支持大扭转/弯度翼型（不再用重心 $z$ 符号判定）。
4. **涡线自由尾迹前提**：要求每条展向材料线为单一流体区间；若下游实体将尾迹截成两段，工作台自动切换为面片推进。

## HTTP 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/schema` | 升力面/机身参数表、默认值与基准列表 |
| `GET` / `POST` | `/api/benchmarks` / `/api/benchmark` | 列出或加载只读设计/文献对照/freeAss/数据集记录；非数据集 POST 支持 `track: "track1" \| "track2"` 切换固定尾迹+RANS头 / 白盒自由尾迹 |
| `POST` | `/api/unlock` | `{"job"}`，将只读对照复制为可编辑计算会话 |
| `POST` | `/api/build` | `{"parts": [{"kind": "wing"\|"body", "params": {...}}]}`，返回 job ID 与预览网格 |
| `POST` | `/api/mesh` | `{"job", "alpha", "size"}`，生成并缓存计算网格 |
| `POST` | `/api/solve` | `{"job", "alpha", "wake": "fixed"\|"free"\|"free_filament", "size", "iterations", "ncpu", "sensitivity"}` |
| `GET` | `/api/mesh?id=...` / `/api/job?id=...` | 查询网格数据或作业状态/结果/日志 |
| `POST` | `/api/cancel` | 终止当前运行子进程 |
| `GET` | `/api/runs` / `/api/run?id=...` | 列出或加载历史运行记录 |

## 当前限制

- 无 CUDA 设备时自动禁用 GPU 选项；命令行显式请求 CUDA 时直接报错。
- 粗网格（如多截面配过大 `size`）可能触发 OCC/Gmsh 非流形边错误，需加密网格或调整站数；`panel.cad_half` 复现逐位一致性时建议 `--ncpu 1`。
- 大迎角（12°–20°）强卷起与大梢根比翼尖自由尾迹按 [docs/ROADMAP_P1.md](../../docs/ROADMAP_P1.md) 持续推进。
