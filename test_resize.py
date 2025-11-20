import mindspore
import mindspore.nn as nn
import mindspore.numpy as np
import mindspore.ops as ops
from mindspore import Tensor
#resize_bilinear = nn.ResizeBilinear()

x = Tensor(np.array([[[[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]]], dtype=np.float32))
# size = x.shape[2:]
# size1 = (size[0] // 2, size[1] // 2)
# y = resize_bilinear(x, (2, 2))
# print(x)
# print(y)


# input_x1 = Tensor(np.array([[0, 1], [2, 1]]).astype(np.float32))
# input_x2 = Tensor(np.array([[0, 1], [2, 1]]).astype(np.float32))
# op = ops.Concat(0)
# output = op([input_x1, input_x2])
# print(output)
size = x.shape[2]
pool = nn.AvgPool2d(kernel_size=size, stride=1)
x = pool(x)
print(size)
print(x)


