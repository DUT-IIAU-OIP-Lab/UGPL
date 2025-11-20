import mindspore
import math
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore.common import initializer as init
from src.var_init import default_recurisive_init, KaimingNormal

class ASPP_simple(nn.Cell):
    """docstring for ASPP_simple, simple means no ReLU """
    def __init__(self, inplanes, planes, rates=[1, 6, 12, 18]):
        super(ASPP_simple, self).__init__()

        self.aspp0 = nn.SequentialCell([nn.Conv2d(inplanes, planes, kernel_size=1,
            stride=1, padding=0, dilation=1, bias=False),
            nn.BatchNorm2d(planes)])
        self.aspp1 = nn.SequentialCell([nn.Conv2d(inplanes, planes, kernel_size=3,
            stride=1, padding=rates[1], dilation=rates[1], bias=False),
            nn.BatchNorm2d(planes)])
        self.aspp2 = nn.SequentialCell([nn.Conv2d(inplanes, planes, kernel_size=3,
            stride=1, padding=rates[2], dilation=rates[2], bias=False),
            nn.BatchNorm2d(planes)])
        self.aspp3 = nn.SequentialCell([nn.Conv2d(inplanes, planes, kernel_size=3,
            stride=1, padding=rates[3], dilation=rates[3], bias=False),
            nn.BatchNorm2d(planes)])

        self.global_avg_pool = nn.SequentialCell([ops.AdaptiveAvgPool2D((1, 1)),
            nn.Conv2d(inplanes, planes, kernel_size=1, stride=1, bias=False)])

        self.reduce = nn.SequentialCell([
            nn.Conv2d(planes*5, planes, kernel_size=1, bias=False),
            nn.BatchNorm2d(planes)]
        )
        self.resize_bilinear = nn.ResizeBilinear()

    def construct(self, x):
        x0 = self.aspp0(x)
        x1 = self.aspp1(x)
        x2 = self.aspp2(x)
        x3 = self.aspp3(x)
        x4 = self.global_avg_pool(x)
        x4 = self.resize_bilinear(x4, x3.size()[2:])
        x = ops.Concat((x0, x1, x2, x3, x4), dim=1)
        x = self.reduce(x)
        return x

class ASPP_module(nn.Cell):
    def __init__(self, inplanes, planes, rate):
        super(ASPP_module, self).__init__()
        if rate == 1:
            kernel_size = 1
            padding = 0
        else:
            kernel_size = 3
            padding = rate
        self.atrous_convolution = nn.Conv2d(inplanes, planes, kernel_size=kernel_size,
            stride=1, pad_mode="pad", padding=padding, dilation=rate)
        self.bn = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU()

        self.__init_weight()

    def construct(self, x):
        x = self.atrous_convolution(x)
        x = self.bn(x)

        return self.relu(x)

    def __init_weight(self):
        for _, cell in self.cells_and_names():
            if isinstance(cell, nn.Conv2d):
                cell.weight.set_data(init.initializer(KaimingNormal(a=math.sqrt(5), mode='fan_out',
                                                                    nonlinearity='relu'),
                                                      cell.weight.shape,
                                                      cell.weight.dtype))
            elif isinstance(cell, nn.BatchNorm2d):
                cell.gamma.set_data(init.initializer('ones', cell.gamma.shape))
                cell.beta.set_data(init.initializer('zeros', cell.beta.shape))
            elif isinstance(cell, nn.Dense):
                cell.bias.set_data(init.initializer('zeros', cell.bias.shape))

class ASPP(nn.Cell):
    def __init__(self, inplanes, planes, rates):
        super(ASPP, self).__init__()

        self.aspp1 = ASPP_module(inplanes, planes, rate=rates[0])
        self.aspp2 = ASPP_module(inplanes, planes, rate=rates[1])
        self.aspp3 = ASPP_module(inplanes, planes, rate=rates[2])
        self.aspp4 = ASPP_module(inplanes, planes, rate=rates[3])

        self.relu = nn.ReLU()
        self.adaptive_avg_pool_2d = ops.AdaptiveAvgPool2D((1, 1))
        self.global_avg_pool = nn.SequentialCell(

            nn.Conv2d(inplanes, planes, 1, stride=1),
            nn.BatchNorm2d(planes),
            nn.ReLU()
        )

        #self.conv1 = nn.Conv2d(planes*5, planes, 1)
        self.conv1 = nn.Conv2d(planes * 4, planes, 1)
        self.bn1 = nn.BatchNorm2d(planes)
        self.resize_bilinear = nn.ResizeBilinear()

    def construct(self, x):
        x1 = self.aspp1(x)
        x2 = self.aspp2(x)
        x3 = self.aspp3(x)
        x4 = self.aspp4(x)
        #x5 = self.adaptive_avg_pool_2d(x)
        #x5 = self.global_avg_pool(x5)

        #x5 = self.resize_bilinear(x5, size=x4.size()[2:])
        op = ops.Concat(1)
        #x = op((x1, x2, x3, x4, x5))
        x = op((x1, x2, x3, x4))

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        return x