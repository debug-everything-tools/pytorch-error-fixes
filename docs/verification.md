# 示例验证记录

[项目首页](../README.md) · [如何引用](citing.md)

本次记录覆盖 macOS arm64 上的 CPU 运行，Python 3.11.14、PyTorch 2.11.0、NumPy 2.4.6。三个脚本均可在仓库根目录直接运行，测试数据只在内存中构造。

| 文件 | 实际检查 | 未覆盖的情况 |
|---|---|---|
| [torch_origin.py](../examples/torch_origin.py) | 在独立 Python 进程中输出解释器、模块路径和包目录。用当前包、无包、同名文件三种条件检查结果 | 未在真实 IDE 与 Jupyter 之间切换内核，未断言扩展可加载 |
| [negative_strides.py](../examples/negative_strides.py) | 原数组被写入 99 后，反向视图第一行变为 `[99, 1, 0]`，张量仍为 `[2, 1, 0]` | 未评估实际图像增强管线的内存峰值 |
| [linear_width.py](../examples/linear_width.py) | 32 和 1 两种批次都从 119072 列变为 800 列，Linear 输出宽度为 300 | 未训练原模型，未比较池化对精度的影响 |

## 本机复查

在能导入对应依赖的 Python 环境执行下面的命令。第一个检查只需要标准库。运行验证时请保留 Python 默认的断言检查。

```bash
python examples/torch_origin.py
python examples/negative_strides.py
python examples/linear_width.py
```

可用 `python -c "import sys, torch, numpy; print(sys.version, torch.__version__, numpy.__version__)"` 记录本机版本。路径、版本号与示例不同是正常的。若反馈差异，请先隐去用户名和私有目录。
