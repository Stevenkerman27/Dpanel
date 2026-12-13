# panel

DPanel 核心三维 P1 Galerkin 面元求解包（唯一生产实现），基于 PyTorch（CPU / CUDA FP64）。

## 模块结构

| 分组 | 核心文件 | 职责 |
|---|---|---|
| 固定尾迹求解 | `p1_galerkin_wall.py`、`p1_lifting_g1.py`、`p1_lifting_g2.py`、`p1_solve_torch.py`、`p1_assembly_torch.py` | P1 Galerkin 弱形式装配、零空间降维、`pressure`/`potential_jump` Kutta 闭合 |
| 速度恢复与力 | `p1_te_recovery.py`、`trefftz_energy_exact.py`、`p1_solution_status.py` | 同节点 `area`/`quadratic` 后缘恢复、精确 Trefftz 诱导阻力、灾变门 |
| 自由尾迹 | `p1_steady_free_wake.py`、`p1_filament_free_wake.py`、`p1_coupled_material_wake.py`、`wake_velocity_methods.py`、`p1_geometry_contact.py` | 材料面片与有限核涡线自由尾迹、L1/L2 双层收敛、几何接触与相交守卫 |
| 几何与网格 | `automatic_wake.py`、`loft_mesh.py`、`p1_symmetry.py`、`adaptive_mesh.py`、`cad_half.py`、`half_surface_mesh.py` | 无标签闭合外壁尖脊识别、参数化对称放样、局部二分、OCC/Gmsh 半模管线 |
| 可微与敏感性 | `p1_cst_gradient.py`、`implicit_wall.py`、`face_sensitivity.py`、`material_adjoint.py` | 固定尾迹隐式伴随与逐块 checkpoint、外壁 VJP、面元法向敏感性云图 |

详细数学模型、数值实现与 API 契约见 [docs/MODEL.md](../docs/MODEL.md)、[docs/NUMERICS.md](../docs/NUMERICS.md)、[docs/INTERFACE.md](../docs/INTERFACE.md)。
