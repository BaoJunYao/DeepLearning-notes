# DeepLearning-notes

这是我参加 Datawhale《深度学习笔记》组队学习的记录仓库，用于整理学习笔记、PyTorch 代码练习和阶段性打卡成果。

## 学习进度

| 章节 | 学习笔记 | 代码练习 | 状态 |
| --- | --- | --- | --- |
| 第 1 章 深度学习简介 | [学习笔记](chapters/chapter01/README.md) | [梯度下降练习](chapters/chapter01/1.6.4.py) | ✅ 已完成 |
| 第 2 章 PyTorch 入门 | [学习笔记](chapters/chapter02/README.md) | [模型参数练习](chapters/chapter02/2.8.5.py) | ✅ 已完成 |
| 第 3 章 多层感知机 | [学习笔记](chapters/chapter03/README.md) | [多层感知机的输出与权重形状](chapters/chapter03/3.9.5.py) | ✅ 已完成 |
| 第 4 章 优化算法 | [学习笔记](chapters/chapter04/readme.md) | [OneCycleLR 学习率调度](chapters/chapter04/4.10.5.py) | ✅ 已完成 |

## Task 1 深度学习基础

完成了第一章和第二章的学习，主要内容包括：

- 神经网络、损失函数、计算图与梯度下降
- PyTorch 自动微分与梯度模式
- Dataset 与 DataLoader 数据加载
- nn.Module 模型组织与参数管理
- 优化器、训练循环与断点续训

通过这两个章节的学习，我初步理解了神经网络的训练原理，以及如何使用 PyTorch 实现完整的训练流程。

## Task 2 多层感知机与优化算法

第三章我用一个两层全连接网络练习图像分类。把 32 张 28 × 28 的灰度图展平后，每张图有 784 个输入特征。第一个线性层有 128 个隐藏单元，所以权重矩阵的形状是 `[128, 784]`。经过 ReLU 和输出层后，每张图得到 10 个分类得分，整批输出的形状是 `[32, 10]`。这次练习让我弄清了为什么批次大小会出现在输出里，而权重矩阵的形状只取决于这一层的输入和输出维度。

第四章我比较了 SGD、带动量的 SGD、Adagrad、RMSprop、Adam、AdamW 和 Muon，重点关注它们怎样利用历史梯度来调整更新方向和步长。我还用 AdamW 和 OneCycleLR 练习了学习率调度。在这道题里，训练 3 轮，每轮更新 10 次参数，调度器就要跟着走 30 步。如果每轮结束才调用一次 `scheduler.step()`，训练结束时学习率还在上升。

后续将继续按照教材顺序学习，持续更新各章节的笔记和代码练习。

## 参考资料

- [Datawhale 深度学习笔记（中文教程）](https://datawhalechina.github.io/deep-learning-notes/zh/)
- [Datawhale 官方 GitHub 仓库](https://github.com/datawhalechina/deep-learning-notes)
- [学习资料许可协议](chapters/LICENSE.txt)
