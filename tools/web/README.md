# 浏览器工作台（tools/web）

本地网页版 DPanel：编辑多部件参数或加载六构型设计库 → 生成计算网格 → 固定/自由尾迹求解 → 3D 逐面 $C_p$、面元法向敏感性与展向载荷查看。本模块只是 `panel/` 的前端与子进程驱动，**不引入独立气动实现**。

## 启动

```powershell
python -m tools.web.server --port 8811   # 浏览器访问 http://127.0.0.1:8811/
```

## 工作流与界面

- **设计库与自定义几何**：右侧可加载 6 种默认对称设计案例（`crm`、`bwb`、`joined`、`box`、`twin_tail`、`blunt_aft`，按网格尺寸 `screen/design/check` 划分，网格与迎角无关），也可「返回几何编辑」编辑多升力面（GRASS 2–5 截面 + `origin`）和任意个椭球机身。
- **视口标签**：**几何**（参数化预览） / **网格**（实际求解三角网格与面板统计） / **结果**（逐面 $C_p$ 着色、半透明尾迹片、可选 `CL`/`CD` 面元法向敏感性云图、展向 $\Gamma$ 与升阻力分布曲线）。
- **求解器配置**：固定尾迹、稳态自由尾迹（面片）或稳态自由尾迹（涡线），统一采用 P1 Galerkin 弱壁面、`pressure`（默认）或 `potential_jump` 闭合、`area` 后缘恢复；支持 CPU / CUDA 装配与独立 CPU 线程数（默认 `min(4, 逻辑核数)`）。
- **双层自由尾迹状态**：结果表分栏显示**工程收敛**（L1：载荷滑窗稳定 + 映射收口 + 当前步几何有效，开启 `stop_at_engineering=True`）与**物理平衡（诊断）**（L2：面积加权滑移与跨片压差，不阻塞收敛与 3D 结果展示）。
- **面元法向敏感性**：勾选后输出全机 `CL` 和压力 `CD` 对逐面外法向位移的一阶导数云图；自由模式冻结末次尾迹。
- **运行历史**：顶栏下拉框自动列出 `runs/web/<时间戳>-<hex6>/` 完整记录，点击即恢复几何、网格、结果与日志。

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
| `GET` | `/api/schema` | 升力面/机身参数表、默认值与参考量 |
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
