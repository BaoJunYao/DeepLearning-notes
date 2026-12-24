import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.optim.lr_scheduler as lr

num_epochs = 3
steps_per_epoch = 10

model = nn.Linear(10, 2)
optimizer = optim.AdamW(model.parameters(), lr=1e-3)
scheduler = lr.OneCycleLR(
    optimizer,
    max_lr=1e-3,
    epochs=num_epochs,
    steps_per_epoch=steps_per_epoch,
)

for epoch in range(num_epochs):
    for _ in range(steps_per_epoch):
        X = torch.randn(16, 10)
        y = torch.randn(16, 2)

        optimizer.zero_grad()
        pred = model(X)
        loss = F.mse_loss(pred, y)

        loss.backward()
        optimizer.step()
        scheduler.step()  # 每更新一次参数，就为下一批设置学习率。
