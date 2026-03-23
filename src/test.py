import torch

# tensor1 = torch.randint(1, 9, (2, 3))
# print(tensor1)
# print(tensor1 + 10)
# print()
#
# # add()，不修改原数据
# print(tensor1.add(10))
# print(tensor1)
# print()
#
# # add_()，修改原数据
# print(tensor1.add_(10))
# print(tensor1)
#
# tensor1 = torch.tensor([[1, 2], [3, 4]])
# tensor2 = torch.tensor([[1, 2], [3, 4]])
# print(tensor1 * tensor2)
# print(tensor1.mul(tensor2))


# # 2维矩阵的矩阵乘法
# tensor1 = torch.tensor([[1, 2, 3], [4, 5, 6]])
# tensor2 = torch.tensor([[1, 2], [3, 4], [5, 6]])
# print(tensor1)
# print(tensor2)
# print(tensor1.mm(tensor2))
# print(tensor1 @ tensor2)
# print(tensor1.matmul(tensor2))
# print()
#
# # 3维张量的矩阵乘法
# tensor1 = torch.tensor([[[1, 2, 3], [4, 5, 6]], [[6, 5, 4], [3, 2, 1]]])
# tensor2 = torch.tensor([[[1, 2], [3, 4], [5, 6]], [[6, 5], [4, 3], [2, 1]]])
# print(tensor1)
# print(tensor2)
# print(tensor1 @ tensor2)
# print(tensor1.matmul(tensor2))


tensor1 = torch.randint(1, 9, (3, 5, 4))
print(tensor1)
print()

# 取 第0维第0
print(tensor1[0])
print()

# 取 第0维所有，第1维第1
print(tensor1[:, 1])
print()

# 取 第0维所有，第1维第1，第2维第3
print(tensor1[2, 1, 3])