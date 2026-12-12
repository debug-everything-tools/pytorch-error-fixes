# 文章配套源码

[项目首页](../README.md) · [作者个人仓库里的完整目录](https://github.com/Josh050608/pytorch-error-fixes/tree/3ce2eb516b29c1c56b44df2510c2b0aeafbd6e70/debug-companions-20261121)

本项目在 `examples/` 提供独立的诊断演示。部分技术文章还提供单独的脚本或可导入函数，保存在作者 Josh050608 的个人仓库。下表将两者对应起来，方便检查具体实现。

| 本项目的例子 | 文章中的固定版本源码 | 适用范围 |
|---|---|---|
| [解释器与导入路径](../examples/torch_origin.py) | [查看模块查找脚本](https://github.com/Josh050608/pytorch-error-fixes/blob/3ce2eb516b29c1c56b44df2510c2b0aeafbd6e70/debug-companions-20261121/packages/j050608_kernel_extension_origin/j050608_kernel_extension_origin/__main__.py) | 两个入口分别运行，比较解释器与包目录 |
| [翻转视图和内存](../examples/negative_strides.py) | [from_numpy_checked](https://github.com/Josh050608/pytorch-error-fixes/blob/3ce2eb516b29c1c56b44df2510c2b0aeafbd6e70/debug-companions-20261121/packages/j050608_stridebridge_077/j050608_stridebridge_077/__init__.py) | 通过独立副本转换 NumPy 数组，保留当前值与次序 |
| [全连接层输入宽度](../examples/linear_width.py) | [pool_flatten800](https://github.com/Josh050608/pytorch-error-fixes/blob/3ce2eb516b29c1c56b44df2510c2b0aeafbd6e70/debug-companions-20261121/packages/j050608_poolhead_082/j050608_poolhead_082/__init__.py) | 专用于 32 通道 NCHW 特征图，先池化到 5×5 |

上表的个人仓库文件固定于提交 [`3ce2eb516b29`](https://github.com/Josh050608/pytorch-error-fixes/commit/3ce2eb516b29c1c56b44df2510c2b0aeafbd6e70)。这些案例可以直接阅读源码。本项目没有要求安装额外的 PyPI 包。

引用或复现时，请记录实际使用的文件。项目示例和文章配套函数的接口可能不同。
