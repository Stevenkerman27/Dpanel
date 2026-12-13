# test

DPanel 的 pytest 分层测试套件，全部在统一环境 `C:/Users/zyx20/anaconda3/envs/myml/python.exe` 下运行。

## 运行命令

```powershell
# 推荐固定 BLAS/OMP 单线程以保证稳定复现
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'

# 微观测试（核函数、装配、Kutta 闭合、双层自由尾迹、几何、伴随、Web/CLI 契约）
python -m pytest -q -p no:cacheprovider --strict-markers -m "not macro" test

# 宏观测试（解析标模、升力线、概念扫角、Euler/自由尾迹端到端验证）
python -m pytest -q -p no:cacheprovider --strict-markers -m macro test
```

## 测试契约原则

- 测试仅校验数学不变量、方程残差、中心差分导数、数据文件（`json`/`npz`）与 API 契约；不从 Markdown 正文抓取文案作断言。
- 详细验证手册见 [docs/VALIDATION.md](../docs/VALIDATION.md)，当前通过基线见 [STATUS.md](../STATUS.md)。
