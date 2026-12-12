# `mat1 and mat2 shapes cannot be multiplied (32x119072 and 800x300)`

[全部案例](../../README.md) · [可运行示例](../../examples/linear_width.py) · [测试记录](../verification.md)

第一块矩阵每行有 **119072** 个特征，第二块矩阵需要 **800** 行。对 `nn.Linear(800, 300)`，实际存储的权重形状是 `[300, 800]`，计算时使用转置。32 是本次的样本数。

## 从出错层向前看

在进入 Linear 之前，打印特征图、展平结果和目标层配置。下面的 `features` 指卷积输出，`head` 指实际接收展平张量的 Linear 层。

```python
print(features.shape)
print(features.flatten(1).shape)
print(head.in_features, head.out_features)
```

示例构造 `[N, 32, 61, 61]`，因为 32 × 61 × 61 恰好是 119072。仅凭错误行无法反推出真实特征图的唯一形状。

## 先决定模型需要保留哪些信息

| 设计目标 | 可选做法 | 代价 |
|---|---|---|
| 需要保留每个空间位置 | 将第一层改为 `nn.Linear(119072, 300)`，按实测输入重新建层 | 权重有 35,721,600 个元素，旧的 800 列权重不能直接沿用 |
| 设计上允许把 32 个通道汇聚到 5×5 | 在展平前加入 `nn.AdaptiveAvgPool2d((5, 5))`，保留原来的 Linear | 权重有 240,000 个元素，但空间细节会被汇聚 |

两行参数量只统计权重，不含偏置。若改变网络，应在创建优化器前完成，重新验证训练和评估表现。

## 验证尾批

运行 `python examples/linear_width.py`。程序对完整批次和尾批分别断言展平宽度、池化结果和输出形状。

```text
batch=32  raw=119072  pooled=800  output=(32, 300)
batch=1  raw=119072  pooled=800  output=(1, 300)
```

两种 batch 都能保留样本数，说明这份示例中的层接口已对齐。最终方案仍取决于真实特征图与任务对空间信息的要求。

[原始问题 · Stack Overflow](https://stackoverflow.com/questions/69778174/runtime-error-mat1-and-mat2-shapes-cannot-be-multiplied-in-pytorch) · [Linear](https://docs.pytorch.org/docs/2.5/generated/torch.nn.Linear.html) · [AdaptiveAvgPool2d](https://docs.pytorch.org/docs/2.5/generated/torch.nn.AdaptiveAvgPool2d.html)
