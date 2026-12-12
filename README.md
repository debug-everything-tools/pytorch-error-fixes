# PyTorch Error Fixes

**从一条报错，找到下一步该检查的值。**

Independent PyTorch troubleshooting guides with runnable checks and expected results.

[案例导航](#按报错查找) · [运行示例](#运行示例) · [验证记录](docs/verification.md) · [引用与复现](docs/citing.md) · [反馈问题](https://github.com/debug-everything-tools/pytorch-error-fixes/issues)

## 按报错查找

| 报错关键词 | 先检查什么 | 可运行示例 |
|---|---|---|
| [`NameError: name '_C' is not defined`](docs/cases/torch-origin.md) | Notebook 和终端找到的 Python、torch 路径是否一致 | [torch_origin.py](examples/torch_origin.py) |
| [`strides of a given numpy array are negative`](docs/cases/negative-strides.md) | 翻转后的数组是否沿负方向读取内存 | [negative_strides.py](examples/negative_strides.py) |
| [`mat1 and mat2 shapes cannot be multiplied`](docs/cases/linear-width.md) | 每个样本展平后的特征数与 `in_features` 是否相等 | [linear_width.py](examples/linear_width.py) |

## 运行示例

在项目根目录运行。第一个脚本只使用 Python 标准库，即使 `import torch` 失败也可以检查路径。

```bash
python examples/torch_origin.py
```

环境中已有 NumPy 和 PyTorch 时，可以运行下面两个 CPU 示例。它们在内存中构造数据，无需下载模型或训练集。

```bash
python examples/negative_strides.py
python examples/linear_width.py
```

以 Linear 为例，`(32x119072 and 800x300)` 的冲突出在 119072 和 800。将 batch 从 32 改成 1，冲突仍然存在。下面是示例选择 5×5 自适应池化后的输出。

```text
batch=32  raw=119072  pooled=800  output=(32, 300)
batch=1  raw=119072  pooled=800  output=(1, 300)
```

池化会改变空间信息。需要保留每个位置时，请先读[两种方案的取舍](docs/cases/linear-width.md)。

## 查源码与引用

- **文章配套代码**　[源码目录](packages/README.md)列出本文示例与作者个人仓库里对应实现的关系，以及固定版本链接。
- **复现实验**　[验证记录](docs/verification.md)注明测试环境、检查项和未覆盖的情况。
- **引用案例**　引用具体判断时附上[案例页、文件路径和提交版本](docs/citing.md)。项目引用信息见 [CITATION.cff](CITATION.cff)。
- **提交新案例**　可按[案例模板](docs/case-template.md)整理最小输入、预期结果和适用条件。

[Debug Everything](https://github.com/debug-everything-tools) 独立维护本项目，与 PyTorch 官方团队无隶属关系。
