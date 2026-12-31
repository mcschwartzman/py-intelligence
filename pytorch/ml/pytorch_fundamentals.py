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

# int 32 tensor
int_32_tensor = torch.tensor([3,6,9],dtype=torch.int32)
print(int_32_tensor* float_32_tensor)

# create a tensor
some_tensor = torch.rand(3, 4)
print(some_tensor)
print(f"Datatype of tensor: {some_tensor.dtype}")
print(f"Shape of tensor: {some_tensor.shape}")
print(f"Device tensor is on: {some_tensor.device}")

# tensor operations
tensor = torch.tensor([1,2,3])
print(tensor + 10)
print(tensor - 10)
print(tensor * 10)
print(tensor * tensor)
print(torch.matmul(tensor, tensor))
print(tensor @ tensor)

# shapes must line up (inner dimensions must match, result has outer dims)
tensor_A = torch.tensor([   [1, 2],
                            [3, 4],
                            [5, 6]
                            ])

tensor_B = torch.tensor([   [7, 8],
                            [9, 10],
                            [11, 12]])

print(torch.matmul(tensor_A.T, tensor_B))

# Tensor aggregation
x = torch.arange(0, 100, 10)
print(torch.min(x), x.min())
print(torch.max(x), x.max())
print(torch.mean(x.type(torch.float32)), x.type(torch.float32).mean())
print(x.sum())
print(x.argmin())
print(x.argmax())

# reshaping, and viewing
x = torch.arange(1., 10.)
print(x)
x_reshaped = x.reshape(1, 9)
print(x_reshaped)
z = x.view(1,9)
z[0] = 99.
print(x, z)

# stacking
x_stacked = torch.stack([x, x, x, x], dim=0)
print(x_stacked)

# squeezing
print(x_reshaped)
print(x_reshaped.squeeze())
print(x_reshaped.squeeze().unsqueeze(1))

# permute
x_original = torch.rand(size=(224, 224, 3))
x_permuted = x_original.permute(2, 0, 1)
print(x_original.shape, x_permuted.shape)

#indexing
x = torch.arange(1, 10).reshape(1, 3, 3)
print(x, x.shape)
print(x[0][2][2])
print(x[:, :, 2])
print(x[0, 2, 2])
print(x[0, :, 2])

# check for gpu access
print(torch.cuda.is_available())

device = "cuda" if torch.cuda.is_available() else "cpu"

print(device)
print(torch.cuda.device_count())

# tensors on the GPU
tensor = torch.tensor([1, 2, 3], device = "cpu")
print(tensor, tensor.device)

tensor_on_gpu = tensor.to(device)
print(tensor_on_gpu, tensor_on_gpu.device)

tensor_on_cpu = tensor.to("cpu")
print(tensor, tensor.device)


#reproducibility
random_tensor_A = torch.rand(3, 4)
random_tensor_B = torch.rand(3, 4)

print(random_tensor_A)
print(random_tensor_B)
print(random_tensor_A == random_tensor_B)

RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)
random_tensor_C = torch.rand(3, 4)

torch.manual_seed(RANDOM_SEED)
random_tensor_D = torch.rand(3, 4)

print(random_tensor_C == random_tensor_D)

#pytorch and numpy

array = np.arange(1.0, 8.0)
tensor = torch.from_numpy(array)
array = np.arange(2.0, 9.0)
print(array,tensor)

# tensor to numpy
tensor = torch.ones(7, dtype=torch.float32)
numpy_tensor = tensor.numpy()
print(tensor,numpy_tensor)
print(tensor+1)