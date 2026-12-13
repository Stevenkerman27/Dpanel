# vspapi — OpenVSP / VSPAERO 客户端

DPanel 内置的轻量级 OpenVSP / VSPAERO 外部对照客户端。纯解析与配置层零依赖（可在 `myml` 环境直接运行测试），仅 `vspapi.api` 在实际驱动 OpenVSP/VSPAERO 时需要外部 OpenVSP 安装目录。

## 模块分层

| 模块 | 需 OpenVSP | 职责 |
|---|---|---|
| `vspapi.tessellate` | 否 | 翼面分块与参考面积（`next_tess_value`、`make_wing_tess_plan`、`wing_area`） |
| `vspapi.config` | 否 | `SweepConfig` $\leftrightarrow$ `.vspaero` 字节稳定读写 |
| `vspapi.mesh` | 否 | `.vspgeom` v3 读写（兼容 3.52 / 3.55+ 面元计数行差异）、面积/质量审计、镜像焊接 |
| `vspapi.results` | 否 | `.polar`、`.history`、`.lod`、`.tec.dat` 解析 |
| `vspapi.health` | 否 | `LECluster` 与 `CLi/CLwtot` 一致性健康检查 |
| `vspapi.api` | **是** | `Case`：建模、网格剖分（`panel`/`vlm`）、运行 VSPAERO 与模式断言 |
| `vspapi.cli` | `sweep` 时 | `python -m vspapi version \| inspect \| sweep` |

## 关键避坑规则

1. **Panel vs VLM 由几何集决定**：VSPAERO 无显式方法开关；`panel` 厚面元须设 `GeomSet=SET_FIRST_USER (3)`、`ThinGeomSet=SET_NONE (-1)` 并确保机翼加入 `SET_FIRST_USER`（不在任何集里会静默退化为 VLM；同时在两集里会被剖分两次）。`Case.assert_mode()` 按湿面积/平面面积比（~1.02 vs ~0.50）自动复核。
2. **前缘聚类保护（`LECluster >= 0.5`）**：厚面元模式下过紧前缘聚类会导致 `CLi` 异常发散（`CLwtot` 保持稳定）。`add_wing` 默认 `LECluster=0.8 / TECluster=0.9` 并拒绝 `< 0.5`，外部对比优先采用 `CLwtot/CDwtot`。
3. **多线程只能走命令行 `-omp N`**：`.vspaero` 里的 `NCPU` 与环境变量 `OMP_NUM_THREADS` 对直接调用的 `vspaero.exe` 无效，会静默退化为单线程；`Case.run(ncpu=N)` 自动拼接 `-omp N`。
4. **跨版本网格差异**：不同 OpenVSP 版本的默认剖分器可造成可观的绝对 $C_L$ 截距差，网格收敛阶梯必须由同一版本生成。

## 用法

```powershell
# 纯层测试（myml 即可，无需 OpenVSP）
python -m pytest -q -p no:cacheprovider test/test_vspapi_core.py

# 驱动外部 OpenVSP（不装包，用环境变量指向安装目录）
$env:VSP_ROOT = 'D:/3D/Projects/OpenVSP-3.56.0-win64'
$env:PYTHONPATH = 'D:/3D/Projects/OpenVSP-3.56.0-win64/python/openvsp;D:/3D/Projects/panel'
python -m vspapi version
```
