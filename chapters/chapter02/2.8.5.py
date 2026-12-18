import torch
import torch.nn as nn

class Demo(nn.Module):
    def __init__(self):
        super().__init__()
        self.tensor = torch.randn(2, 2, requires_grad=True)
        self.param = nn.Parameter(torch.randn(2, 2))

model = Demo()
print([name for name, _ in model.named_parameters()])

'''
['param']
'''