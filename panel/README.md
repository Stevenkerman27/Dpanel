# panel

DPanel 核心三维 P1 Galerkin 面元求解包（唯一生产实现），基于 PyTorch（CPU / CUDA FP64）。

## 模块结构

| 分组 | 核心文件 | 职责 |
|---|---|---|
| 固定尾迹求解 | `p1_galerkin_wall.py`、`p1_lifting_g1.py`、`p1_lifting_g2.py`、`p1_solve_torch.py`、`p1_assembly_torch.py`、`p1_triton_kernels.py` | P1 Galerkin 弱形式装配、融合 Triton CUDA 核、零空间降维、`pressure`/`potential_jump` Kutta 闭合 |
| 速度恢复与力 | `p1_te_recovery.py`、`trefftz_energy_exact.py`、`compressibility.py`、`actuator_disk.py` | 同节点 `area`/`quadratic` 后缘恢复、精确多翼 Trefftz 诱导阻力、3D Göthert 压缩性、Conway 闭式作动盘 |
| 自由尾迹 | `p1_steady_free_wake.py`、`p1_filament_free_wake.py`、`p1_free_wake_common.py`、`p1_geometry_contact.py`、`wake_far_field.py` | 材料面片与有限核涡线自由尾迹、共享 Anderson/L1/L2 框架、2D 精确切片与壁面接触守卫、半无限远场延拓 |
| 几何与网格 | `universal_mesher.py`、`automatic_wake.py`、`loft_mesh.py`、`p1_symmetry.py`、`adaptive_mesh.py`、`cad_half.py`、`half_surface_mesh.py` | 统一纯几何半模 Gmsh 5 网格器、自动尾缘与局部桥接、参数化放样、局部二分、OCC/Gmsh 半模管线 |
| 可微与敏感性 | `p1_cst_gradient.py`、`implicit_wall.py`、`face_sensitivity.py`、`adjoint_amr.py`、`material_adjoint.py` | 固定/冻结尾迹隐式伴随与融合 Triton 反向核、外壁 VJP、面元法向敏感性云图与伴随 AMR |
| 独立神经模块 (P3) | `neural/`（`features.py`、`sensors.py`、`backbones.py`、`aphynity.py`、`guards.py`、`exact_bridge.py`、`rans_config.py`） | 独立于白盒 Track 1/2（见 [docs/README.md](../docs/README.md)）：`FEATURE_SCHEMA_V5` `(16, 13, 3)`、5 通道 `PanelOutlet(cp, u_e, phi)`、保载荷投影、主干与 APHYNITY 修正头、风险护栏与 VJP 桥接 |

详细数学模型、数值实现与 API 契约见 [docs/MODEL.md](../docs/MODEL.md)、[docs/NUMERICS.md](../docs/NUMERICS.md)、[docs/INTERFACE.md](../docs/INTERFACE.md)。
