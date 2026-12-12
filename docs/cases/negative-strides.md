# NumPy 翻转后出现 `some of the strides of a given numpy array are negative`

[全部案例](../../README.md) · [可运行示例](../../examples/negative_strides.py) · [测试记录](../verification.md)

一张图片水平翻转后，形状可以完全不变。变化的是访问相邻像素时，指针在内存中移动的方向。先看翻转后数组的 `strides`，其中的数字以字节为单位。

```python
import numpy as np
import torch

x = np.arange(6, dtype=np.int64).reshape(2, 3)
view = x[:, ::-1]
print(view.strides)  # (24, -8)
tensor = torch.from_numpy(view.copy(order="C"))
assert tensor[0].tolist() == [2, 1, 0]
```

## 怎样保留翻转结果

在送入 `torch.from_numpy` 之前复制一次，得到独立、按 C 顺序排列的数组。这里的复制会额外占用一份数组的内存。若数据已是 Tensor，也可以在 Tensor 上用 `torch.flip` 完成翻转，注意选择正确的轴。

## 怎样验证存储关系

运行 `python examples/negative_strides.py`。示例在转换后把原数组的一个元素改成 99，然后读取同一位置。

```text
view strides = (24, -8)
view row = [99, 1, 0]
tensor row = [2, 1, 0]
```

视图仍跟随原数组变化。张量保持复制时的顺序，因为它共享的是复制后那份 NumPy 数据。在图像增强流程中，还应确认翻转轴对应期望的宽度或高度。

[原始问题 · PyTorch 论坛](https://discuss.pytorch.org/t/torch-from-numpy-not-support-negative-strides/3663) · [torch.from_numpy](https://docs.pytorch.org/docs/2.5/generated/torch.from_numpy.html) · [NumPy 步长](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.strides.html)
