theta = 5.0
lr = 0.1

loss1 = (theta - 3) ** 2
grad = 2 * (theta - 3)

theta = theta - lr * grad
loss2 = (theta - 3) ** 2

print(f'theta: {theta:.4f}')
print(f'loss1: {loss1:.4f}')
print(f'loss2: {loss2:.4f}')


'''
theta: 4.6000
loss1: 4.0000
loss2: 2.5600
'''