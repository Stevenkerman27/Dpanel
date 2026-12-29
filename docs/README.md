# 文档索引

`docs/` 只保留面向未来开发的**核心技术规格与当前路线图**，不堆叠历史流水账、门禁回执或 `archive/`（历史见 `git log`；当前进度与阻塞只写根目录 [STATUS.md](../STATUS.md)）。

## 主线定义（唯一真相源）

> **Track 1 与 Track 2 均专指白盒 DPanel 求解器**；神经网络模块（`panel/neural/`）完全独立于二者之外，不占用 Track 编号。项目已取消 `Track 3` 编号。

| 名称 | 定位与尾迹模式 | 核心入口 | 角色与当前约定 |
|---|---|---|---|
| **Track 1** | 白盒固定尾迹求解器（`fixed`） | `panel/p1_lifting_g2.py::solve_multi`、`FixedWakePolarSolver`、`panel/p1_cst_gradient.py`、`panel/p1_implicit_wake.py`、`panel/compressibility.py`、`panel/actuator_disk.py` | **默认主线**与**唯一锁定的 P3 训练/制标物理基线**。支持 3D Göthert 亚声速压缩性（$M \in [0, 0.7]$，带作动盘限 $M=0$）、精确多翼 Trefftz `CDi`、Conway (1995) 闭式作动盘、直尾段紧凑合并与全 GPU 隐式伴随。 |
| **Track 2** | 白盒自由尾迹求解器（默认涡线 `free_filament`；可选面片 `free_sheet`） | `panel/p1_filament_free_wake.py::solve_filament_free_wake`、`panel/p1_steady_free_wake.py::solve_steady_free_wake`；共用 `panel/p1_free_wake_common.py`、`panel/p1_geometry_contact.py`、`panel/wake_far_field.py` | **独立白盒研发**（见 [ROADMAP_P1.md](ROADMAP_P1.md)），**不用于 P3 训练制标**。采用 L1 工程收敛与 L2 物理平衡解耦；混合近场面片+远场涡丝（`near_wake_mode`）与 `squire_diffusion` 为显式 opt-in 实验开关（默认关闭）。 |
| **独立模块：P3 神经代理与修正头** | 面板快代理 $\hat{F}_p$、RANS 残差修正头 $F_a$、`DirectAeroNet`、`HybridAeroModel` | `panel/neural/`（训练/评估脚本在 `tools/neural/`，产物在 `models/{panel_surrogate,rans_head}/`） | **独立模块**（见 [ROADMAP_P3_NEURAL.md](ROADMAP_P3_NEURAL.md)）。**唯一现役特征契约 `feature_version="v5"`**（`FEATURE_SCHEMA_V5`，`(16, 15, 3)`，5 通道 `PanelOutlet(cp, u_e, phi)`），物理输入与制标锁死 **Track 1 固定尾迹**。 |
| **外部数据管线：`S-A RANS/`** | 本地 STAR-CCM+ `2602` 多翼 S-A RANS 网格、求解与审计 | `S-A RANS/rans_ops.py`（见 [S-A RANS/README.md](../S-A%20RANS/README.md)） | 数据生产与物理审计工具（无 Track 编号），不计入公开五折 `public_cv5`。 |

> **Web UI 切换说明**：[tools/web](../tools/web/README.md) 界面中的 `track1` 按钮运行 **Track 1 固定尾迹**（无作动盘且存在兼容权重时，额外可选叠加独立的 RANS 修正头推理）；`track2` 运行 **Track 2 涡线自由尾迹**。

## 技术规格目录

```text
docs/
├── README.md            本页（主线唯一定义表、索引与文档纪律）
├── ROADMAP_P1.md        Track 2 自由尾迹与白盒面元工程任务清单
├── ROADMAP_P3_NEURAL.md 独立 P3 神经增广模块路线图
├── MODEL.md             数学模型：控制方程、P1 离散、Kutta 闭合、速度恢复、力与 Trefftz、尾迹三轴架构、可微链
├── NUMERICS.md          数值实现：装配、约束降维、非线性求解、L1/L2 双层收敛判据、反传内存与硬件约束
├── INTERFACE.md         代码契约：目录职责、生产调用链、自动外壁/放样/对称接口、默认值、输出字段与异常
└── VALIDATION.md        验证手册：微观/宏观测试、解析标模、Track 1/2 基准与 VSPAERO/Euler/PROWIM 对照入口
```

## 模块入口

| 模块 | 说明 |
|---|---|
| [panel/README.md](../panel/README.md) | 核心 P1 面元求解器（Track 1/2）与独立 `panel/neural/` 模块 |
| [tools/web/README.md](../tools/web/README.md) | 本地浏览器工作台（建体、网格、Track 1/2 切换、3D Cp 与法向敏感性） |
| [vspapi/README.md](../vspapi/README.md) | 外部 OpenVSP / VSPAERO 对照客户端 |
| [test/README.md](../test/README.md) | pytest 分层测试套件与运行命令 |
| [models/README.md](../models/README.md) | 独立 P3 模型注册表与实验产物目录约定 |
| [S-A RANS/README.md](../S-A%20RANS/README.md) | 本地 STAR-CCM+ 多翼 S-A RANS 建库管线 |
| [runs/README.md](../runs/README.md) | 白盒运行产物目录约定（`.gitignore`） |
| [monitor/README.md](../monitor/README.md) | GitHub 只读监听工具（按需） |

## 维护规则

1. **单一真相源**：主线定义只维护在本页上表，环境/协作约束只写 [AGENTS.md](../AGENTS.md)，进度快照只写 [STATUS.md](../STATUS.md)。
2. **定义与进度分离**：公式/契约写进 `docs/` 对应文件，修改算法或接口时直接更新正文并删除失效描述。
3. **测试不绑定文档正文**：pytest 只校验数据文件（`json`/`npz`）与代码契约。
