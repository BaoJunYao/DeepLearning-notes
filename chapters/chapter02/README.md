# 第 2 章 PyTorch 入门｜我的学习笔记

第一章我已经知道模型是怎么根据损失和梯度调整参数的。这一章我想弄清楚这些步骤在 PyTorch 里具体怎么实现。一轮训练从准备数据开始，接着用模型做预测、计算损失、反向传播、更新参数，最后验证模型的效果。训练时间长了，还得考虑中断以后怎么接着练。

## 2.1 PyTorch 中的自动微分：从前向计算到反向传播

我先用 `x = 3`、`y = 4` 理解计算图。前向计算先得到 `q = x × y = 12`，再得到 `z = q² = 144`。给输入设置 `requires_grad=True` 后，PyTorch 会在计算时记录这些依赖关系。`grad_fn` 记录的是产生当前张量的反向传播节点，比如乘法的 `MulBackward0`、正弦的 `SinBackward0`、点积的 `DotBackward0`。直接创建的 `x` 和 `y` 是叶子张量，它们的 `grad_fn` 为 `None`。在反向传播开始前，`x.grad` 和 `y.grad` 也都是 `None`。

调用 `z.backward()` 后，我从输出往回算。平方这一步传给 `q` 的梯度是 `2 × 12 = 24`，乘法对 `x` 的导数是 4，对 `y` 的导数是 3，所以 `x.grad = 96`，`y.grad = 72`。我把 `x.grad = 96` 理解为只改动 `x` 一点点，`z` 大约会增加这个变化量的 96 倍。当输出有多个元素时，我需要给它们指定反传的权重，也可以先用 `sum()` 得到一个标量，再求总和的梯度。

`torch.autograd.grad()` 可以直接返回梯度，`create_graph=True` 会记录计算梯度的过程。比如前面 `z` 对 `x` 的一阶导数是 `32x`，我再对它求一次导，就能得到二阶导数 32。

我把 Jacobian 理解成一张偏导数表，行对应输出，列对应输入。假如输出是 `a = x + y` 和 `b = x × y`，当 `x = 3`、`y = 4` 时，两行分别是 `[1, 1]` 和 `[4, 3]`。VJP 给两个输出指定权重 `[1, 2]`，按行加权得到 `[9, 7]`。JVP 给输入指定变化方向 `[1, 0]`，算出来是 `[1, 4]`，表示两个输出随 `x` 的变化率。神经网络训练通常有很多参数和一个标量损失，所以常用反向传播来求这些参数的梯度。

我还记下几个实际使用时的细节。反传后通常要重新做一次前向计算，如果想复用同一张计算图，可以在第一次反传时设置 `retain_graph=True`。`.grad` 会累加，中间变量的梯度默认不保存在 `.grad` 中，想查看时可以提前调用 `retain_grad()`。像 `add_()` 这样的原地操作可能改掉反传需要的值，我写代码时会留意。

## 2.2 PyTorch 中的梯度模式：控制计算图的记录

我把梯度模式理解成控制计算图的开关。训练时需要记录前向计算，才能用 `backward()` 求梯度。验证时只需要预测值和损失，就可以用 `with torch.no_grad()` 暂停记录，节省内存。比如 `x` 已经设置了 `requires_grad=True`，在 `no_grad()` 里面算 `y = x²`，这次计算得到的 `y` 不会带上求导记录，原来的 `x.requires_grad` 仍然是 `True`。

如果某段计算需要临时恢复梯度记录，我可以在 `no_grad()` 中使用 `enable_grad()`。`set_grad_enabled()` 可以通过布尔值切换是否记录。确定只做预测时，还可以用 `inference_mode()`。我会把 `model.eval()` 和梯度模式分别记住，前者控制 Dropout、BatchNorm 等模块在评估时的行为，后者控制计算图是否记录。

## 2.3 PyTorch 中的数据加载：Dataset、DataLoader 与批处理

我把 `Dataset` 理解成一个可以按下标取样本的数据集。通常需要实现 `__len__()` 和 `__getitem__()`，分别告诉程序有多少个样本，以及怎么拿到第几个样本。`DataLoader` 再负责取出多个样本、组成 mini-batch。如果一共有 100 个样本，`batch_size=32`，保留最后一个不满的 batch 时，一轮会取出 32、32、32、4 个样本。训练时设置 `shuffle=True`，可以在每轮打乱取样顺序。

样本形状不一致时，比如句子有长有短，我可以用 `collate_fn` 自己规定怎么拼成一个 batch。对于连续读取的数据，还可以使用基于 `__iter__()` 的 `IterableDataset`。在我自己的 Windows 电脑上，调试时先用 `num_workers=0`，之后根据加载速度决定是否增加 worker。`persistent_workers` 可以让 worker 在不同 epoch 之间继续工作，`pin_memory` 则主要用于加快 CPU 到 GPU 的数据传输。

## 2.4 PyTorch 中的 nn.Module：组织模型、参数与状态

我用第一章的 `y = w × x + b` 来理解 `nn.Module`。把模型的计算过程写进 `forward()`，使用时直接调用 `model(x)` 得到输出。把权重和偏置定义成 `nn.Parameter` 并赋给 Module 的属性，PyTorch 就能通过 `model.parameters()` 找到它们，交给优化器更新。简单的 ReLU 可以使用 `nn.functional.relu()`，有自身状态的层也可以直接组织为 `nn.Module`。

模型里还有一些需要保存的状态，比如 BatchNorm 的运行均值和方差，可以用 `register_buffer()` 来登记。Parameter 和 Buffer 都会随模型的 `to(device)` 移动，默认持久化的 Buffer 也会和 Parameter 一起出现在 `state_dict()` 中。我会用 `nn.ModuleList` 或 `nn.Sequential` 组织多层网络，让其中的子模块和参数被自动管理。遇到输入维度暂时不确定的情况，可以用 `nn.LazyLinear`，等第一次前向计算时再初始化参数。

我还要记得训练前调用 `model.train()`，验证前调用 `model.eval()`。比如 Dropout 在训练时会随机丢弃部分元素，评估时会关闭这个行为。验证阶段通常还会配合 `no_grad()` 使用。

## 2.5 PyTorch 中的优化器：从梯度到参数更新

我继续用第一章的练习理解优化器。如果损失是 `(w − 3)²`，初始值 `w = 5`，学习率是 `0.1`，反向传播算出来的梯度是 4。接着调用优化器的 `step()`，普通 SGD 就会把参数更新成 `5 − 0.1 × 4 = 4.6`。

下面三行是我记住的一次参数更新的顺序。

```python
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

第一步清掉上一次的梯度，第二步计算当前损失的梯度，第三步根据梯度和优化器的状态修改参数。`zero_grad(set_to_none=True)` 会把旧梯度设为 `None`，有计划地保留旧梯度还可以用来做梯度累积。不同参数可以分到不同参数组并设置各自的学习率。带动量的 SGD 和 Adam 等优化器会记住之前的梯度信息，这些状态可以通过 `optimizer.state_dict()` 保存下来。`foreach` 和 `fused` 是执行更新的不同方式，我可以先用默认配置练习。

## 2.6 PyTorch 中的训练循环：把数据、模型和优化器连接起来

我把教材中的 MNIST 分类任务看成一个以后还可以反复使用的训练模板。训练开始前先固定随机数种子、选好计算设备，再准备数据集、模型、损失函数、优化器和指标。模型放在哪个设备上，送进去的输入和标签也要放到对应设备上。我现在的电脑用 CPU 就能完成这一章的基础练习。

每个 epoch 先调用一次 `train_one_epoch()`，在 `model.train()` 模式下取出一个 batch，完成预测、计算损失、反向传播和参数更新。所有 batch 训练完后，再调用 `evaluate()`，切换到 `model.eval()` 并关闭梯度记录，统计验证集上的损失和准确率。TorchMetrics 可以用 `update()` 累积每个 batch 的指标，最后用 `compute()` 得到结果，统计完一轮再用 `reset()` 清空状态。如果最后一个 batch 的样本数更少，计算整个数据集的平均损失时，我会按样本数加权。

## 2.7 PyTorch 中的 Checkpoint：中断训练后如何继续

我把 Checkpoint 理解成训练进度的存档。比如计划训练 5 个 epoch，刚完成第 3 轮时程序中断，我希望重新启动后从第 4 轮开始。为了恢复当时的训练状态，需要保存当前的 `epoch`、`model.state_dict()` 和 `optimizer.state_dict()`。Adam 会根据过去的梯度信息调整更新，因此恢复它的内部状态也很重要。

保存时我会把这些内容放进一个字典，用 `torch.save()` 写到文件里。恢复时，先创建相同结构的模型和对应的优化器，再读取 checkpoint，分别用 `load_state_dict()` 恢复它们，并从记录的 epoch 下一轮接着训练。加载时可以用 `map_location` 把张量映射到当前设备。后续如果需要更精确地恢复训练，还可以把学习率调度器、随机数生成器状态和训练指标等一起记录下来。

## 2.8 Chapter 2 练习题：PyTorch 基础与训练流程

我把章末的前四道题串回到训练循环里。`Dataset` 通过 `__len__()` 和 `__getitem__()` 提供样本，`DataLoader` 组织 mini-batch。验证时用 `model.eval()` 切换模块行为，同时用 `torch.no_grad()` 关闭梯度记录。训练时按 `zero_grad()`、`backward()`、`step()` 的顺序更新参数。想从一次中断的 Adam 训练继续，就记下模型状态、优化器状态和已经完成的 epoch。

最后一道题给模型设置了两个都能求梯度的属性，一个是普通 Tensor，另一个是 `nn.Parameter`。我理解这道题在考模型的参数注册机制。`requires_grad=True` 决定张量是否需要梯度，把 Parameter 赋给 Module 的属性才会自动登记为模型参数。所以用 `named_parameters()` 查看参数名，结果应当是下面这样。

```text
['param']
```

参考 Datawhale《深度学习笔记》中文版第 2 章，PDF 第 76–170 页，以及 2.1–2.7 节配套学习笔记。[中文教程](https://datawhalechina.github.io/deep-learning-notes/zh/)
