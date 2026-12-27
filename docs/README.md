# 文档索引

`docs/` 只保留面向未来开发的**核心技术规格与当前路线图**，不存放历史测试流水账、临时门禁报告或 PR 回执（历史由 `git log` 保存；当前进度与阻塞只写根目录 [STATUS.md](../STATUS.md)）。

```text
docs/
├── README.md           本页（索引与文档纪律）
├── ROADMAP_P1.md       P1/P2 阶段任务清单（大迎角自由尾迹与面元法工程收口）
├── ROADMAP_P3_NEURAL.md P3 路线图（可微智能增广三维面元求解器）
├── MODEL.md            数学模型：控制方程、P1 离散、Kutta 闭合、速度恢复、力与 Trefftz、尾迹三轴架构、可微链
├── NUMERICS.md         数值实现：装配、约束降维、非线性求解、灾变门、双层自由尾迹收敛、反传内存与硬件约束
├── INTERFACE.md        代码契约：目录职责、生产调用链、自动外壁/放样/对称接口、默认值、输出字段与异常
└── VALIDATION.md       验证手册：微观/宏观测试、解析标模、概念扫角与 VSPAERO/Euler 对照入口
```

## 模块入口

| 模块 | 说明 |
|---|---|
| [panel/README.md](../panel/README.md) | 核心 P1 面元求解器、自动外壁、放样网格与可微伴随 |
| [tools/web/README.md](../tools/web/README.md) | 本地浏览器工作台（建体、网格、求解、3D Cp 与法向敏感性） |
| [vspapi/README.md](../vspapi/README.md) | 外部 OpenVSP / VSPAERO 对照客户端与环境注意事项 |
| [test/README.md](../test/README.md) | pytest 分层测试套件与运行命令 |
| [monitor/README.md](../monitor/README.md) | GitHub 只读监听工具（按需） |
| [models/README.md](../models/README.md) | P3 神经模型注册表与实验产物目录约定 |
| [S-A RANS/README.md](../S-A%20RANS/README.md) | 本地 STAR-CCM+ 多翼 S-A RANS 建库管线、物理门禁与收敛判据规范 |

## 维护规则

1. **定义与进度分离**：架构/公式/契约写进 `docs/` 对应文件；当前基线、测试状态和近期阻塞只写根目录 `STATUS.md`。
2. **禁止堆叠历史日志**：修改接口或算法时直接更新规格正文，删除失效说明，不另开 `*_PROTOCOL.md`、`*_RESULTS.md` 或 `archive/` 文件。
3. **测试不绑定文档正文**：pytest 只校验数据文件（`json`/`npz`）和代码契约，不抓取 Markdown 正文措辞。
4. **单一环境与外部依赖**：统一使用 `C:/Users/zyx20/anaconda3/envs/myml/python.exe`；OpenVSP 通过 `PYTHONPATH` 引用外部安装目录；`runs/`、`papers/`、`audit/` 不入库。
