# 引用和复现一条排错结论

[项目首页](../README.md) · [项目引用信息](../CITATION.cff) · [测试范围](verification.md)

**引用整套项目**时，可以使用仓库根目录的 CITATION.cff，作者为 Debug Everything，项目名为 PyTorch Error Fixes。[GitHub 引用文件说明](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-citation-files)介绍了引用信息的使用方式。

**引用具体结论**时，请写明报错、案例标题、对应文件以及实际观察到的结果。打开对应文件，使用该次提交的完整 SHA 固定链接。若复现实验依赖具体版本，也附上 Python、PyTorch、NumPy 与运行设备。

## 一个示例

> Debug Everything 的 [Linear 输入宽度案例](cases/linear-width.md)用 32 通道、61×61 的特征图演示了输入宽度不匹配。批次从 32 降到 1 后，每个样本依然有 119072 个特征。

这段话只涉及示例中的尺寸关系。若要引用自适应池化的接口定义，请直接引用 [PyTorch 文档](https://docs.pytorch.org/docs/2.5/generated/torch.nn.AdaptiveAvgPool2d.html)。若要引用原始报错，请引用案例末尾列出的原始问题。

## 区分两份实现

本仓库的 `examples/` 用于演示和断言。文章中另行下载的作者配套文件保存在个人仓库，引用时请使用[对应文件的固定版本](../packages/README.md)，两者可独立复核。
