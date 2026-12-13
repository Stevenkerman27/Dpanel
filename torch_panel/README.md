# torch_panel

历史对照子包：早期从 GRASS 提取的可微 PyTorch 面元核原型（非当前 P1 Galerkin 生产求解路径，生产求解在 [panel/](../panel/README.md)）。

| 文件 | 作用 |
|---|---|
| `kernels.py` | 三角形常/偶极势核与 PyTorch 自动微分 |
| `symmetry.py` | 镜像半模装配：`A_half = A_RR + A_RL` |
| `nonlifting.py` | 非升力源分布势与几何梯度 |

许可证：`LICENSE-APACHE-2.0.txt`（沿用上游）。对应测试：`test/test_torch_panel_*.py`。
