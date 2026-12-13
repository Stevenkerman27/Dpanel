# DPanel

鲁棒、快速、方法论清晰的可微三维面元气动求解器（PyTorch P1 Galerkin 壁面），维护**固定尾迹**与**自由尾迹**两条工程主线，面向概念设计、气动载荷分析与梯度优化。

## 快速开始

全项目统一使用 `myml` Python 环境（`C:/Users/zyx20/anaconda3/envs/myml/python.exe`）：

```powershell
# 启动本地 Web 工作台（默认端口 8811）
python -m tools.web.server --port 8811

# 运行微观单元/接口测试
python -m pytest -q -p no:cacheprovider --strict-markers -m "not macro" test

# 运行宏观无粘气动验证
python -m pytest -q -p no:cacheprovider --strict-markers -m macro test

# 概念设计六构型批算 / 自由尾迹大迎角研究
python -m tools.concept_sweep --case designs --out runs/cases/designs.json
python -m tools.concept_sweep --case residuals --out runs/studies/residuals.json
```

## 文档导航

- **当前状态与下一步**：[STATUS.md](STATUS.md)
- **P1 开发路线图（大迎角自由尾迹）**：[docs/ROADMAP_P1.md](docs/ROADMAP_P1.md)
- **协作与工程规范**：[AGENTS.md](AGENTS.md)
- **技术文档索引**：[docs/README.md](docs/README.md)（[模型](docs/MODEL.md) · [数值](docs/NUMERICS.md) · [接口](docs/INTERFACE.md) · [验证](docs/VALIDATION.md)）
- **浏览器工作台**：[tools/web/README.md](tools/web/README.md)
