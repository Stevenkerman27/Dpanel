# DPanel

鲁棒、快速、方法论清晰的可微三维面元气动求解器（PyTorch P1 Galerkin 壁面）。白盒求解器维护 **Track 1（固定尾迹）** 与 **Track 2（自由尾迹）** 两条主线；P3 神经代理与修正头（`panel/neural/`）为独立模块，训练与制标基线锁死 Track 1 固定尾迹（唯一定义表见 [docs/README.md](docs/README.md)）。

## 快速开始

在 [AGENTS.md](AGENTS.md) 规定的统一 `myml` Python 环境下运行：

```powershell
# 启动本地 Web 工作台（默认端口 8811）
python -m tools.web.server --port 8811

# 运行微观单元/接口测试
python -m pytest -q -p no:cacheprovider --strict-markers -m "not macro" test

# 运行宏观无粘气动验证
python -m pytest -q -p no:cacheprovider --strict-markers -m macro test

# 概念设计六构型批算 / Track 2 自由尾迹大迎角研究
python -m tools.concept_sweep --case designs --out runs/cases/designs.json
python -m tools.concept_sweep --case residuals --out runs/studies/residuals.json
```

## 文档导航

- **当前状态与下一步**：[STATUS.md](STATUS.md)
- **协作与环境规范**：[AGENTS.md](AGENTS.md)（Gemini 专用校准见 [GEMINI.md](GEMINI.md)）
- **主线总表与技术文档索引**：[docs/README.md](docs/README.md)（[模型](docs/MODEL.md) · [数值](docs/NUMERICS.md) · [接口](docs/INTERFACE.md) · [验证](docs/VALIDATION.md)）
- **路线图**：[Track 2 / 白盒](docs/ROADMAP_P1.md) · [P3 独立神经模块](docs/ROADMAP_P3_NEURAL.md)
- **浏览器工作台**：[tools/web/README.md](tools/web/README.md)
