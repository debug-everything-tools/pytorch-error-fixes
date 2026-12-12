# Notebook 导入 torch 时提示 `NameError: name '_C' is not defined`

[全部案例](../../README.md) · [检查脚本](../../examples/torch_origin.py) · [测试记录](../verification.md)

同一段代码在 IDE 中正常，换到 Notebook 却在导入时失败。先确认两个入口使用的解释器和包路径。即使终端里运行过 pip，Notebook 也可能指向另一个环境。

## 对照两个入口

在 IDE 或终端中进入项目根目录，运行下面的命令。

```bash
python examples/torch_origin.py
```

重启报错的 Notebook 内核，在第一次导入 torch 之前运行下面这个单元格。工作目录不同就将路径换成脚本的实际位置。

```ipython
%run ./examples/torch_origin.py
```

| 观察到的值 | 下一步 |
|---|---|
| 两边的 `python` 不同 | 在 Notebook 里选择预期的解释器，重启内核再查一次 |
| `torch_origin` 指向项目中的 torch.py | 检查脚本是否与包重名。确认后改名，重启进程 |
| `torch_origin` 为 None | 检查 `package_dirs`。若也为空，再用报告里的解释器检查安装记录与搜索路径 |
| 路径一致，导入仍失败 | 单独运行 `import torch`，保留最早出现的扩展加载异常，继续检查包文件和二进制依赖 |

`already_loaded` 为 True 时，查到的可能是当前进程已经加载的模块。换一个新内核重测更容易解释结果。这个探针查看 Python 的模块查找结果，不能证明底层动态库可以载入。

## 验证

在原先失败的入口执行下列代码。只有导入和张量运算都通过，才继续恢复项目原本的导入顺序。

```python
import torch
print(torch.__file__)
assert torch.tensor([1, 2]).sum().item() == 3
```

[原始问题 · Stack Overflow](https://stackoverflow.com/questions/54408973/name-c-is-not-defined-pytorchjupyter-notebook) · [Python 模块查找机制](https://docs.python.org/3/library/importlib.html#importlib.util.find_spec)
