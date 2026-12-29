import torch
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt 
print(torch.__version__)

# create tensors

print("Scalar:")
scalar = torch.tensor(7)
print(scalar.item())
print(scalar.ndim)

print("Vector:")
vector = torch.tensor([7, 7])
print(vector.shape)
print(vector.ndim)

print("MATRIX")
MATRIX = torch.tensor([ [ 7, 8  ],
                        [ 9, 10 ]])
print(MATRIX.shape)
print(MATRIX.ndim)

print("TENSOR")
TENSOR = torch.tensor([[[ 1, 2, 3],
                        [ 4, 5, 6],
                        [ 7, 8, 9],
                        ]])
print(TENSOR.shape)
print(TENSOR.ndim)
print(TENSOR[0])

# random tensors
random_tensor = torch.rand(3, 4)
print(random_tensor)
print(random_tensor.shape)
print(random_tensor.ndim)

# create a random tensor with similar shape to an image tensor
random_image_size_tensor = torch.rand(size=(3, 224, 224))
print(random_image_size_tensor)
print(random_image_size_tensor.shape, random_image_size_tensor.ndim)

# create a tensor of all zeros
zeros = torch.zeros(size=(3, 4))
print(zeros)

# create ones tensor
ones = torch.ones(size=(3, 4))
print(ones)

# use torch.range()
one_to_ten = torch.arange(0, 10, step=1)
print(one_to_ten)

# tensor like
ten_zeros = torch.zeros_like(one_to_ten)
print(ten_zeros)

# float32 tensor
float_32_tensor = torch.tensor([3.0, 6.0, 9.0], dtype=torch.float32, device=None, requires_grad=False)
print(float_32_tensor)

# float 16 tensor
float_16_tensor = float_32_tensor.type(torch.float16)
print(float_16_tensor)