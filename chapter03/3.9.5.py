import torch
import torch.nn as nn


model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
)

x = torch.randn(32, 1, 28, 28)
logits = model(x)

print('logits.shape:', logits.shape)
print('weight.shape:', model[1].weight.shape)

# logits.shape: torch.Size([32, 10])
# 每行对应一张图片，10 列分别是数字 0 到 9 的分类得分（未经 Softmax）。
#
# weight.shape: torch.Size([128, 784])
# model[0] 是 Flatten，model[1] 是第一个线性层。
# 每个隐藏单元对 28 × 28 个像素各有一个权重，共 128 行。
# 32 张图片共享这组权重，偏置单独保存在 model[1].bias 中。
