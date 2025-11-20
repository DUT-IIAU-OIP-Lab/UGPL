import mindspore
import mindspore.nn as nn
import numpy as np
import mindspore.ops as ops
from src.resnet import resnet50 as resnet


class CoattentionModel(nn.Cell):
    def __init__(self, num_classes, all_channel=256, all_dim=56 * 56):  # 473./8=60
        super(CoattentionModel, self).__init__()
        self.encoder = resnet(num_classes)

        self.linear_e = nn.Dense(all_channel, all_channel)
        self.channel = all_channel
        self.dim = all_dim

        self.gate = nn.Conv2d(all_channel, 1, kernel_size=1)
        self.gate_s = nn.Sigmoid()
        self.convlast = nn.Conv2d(all_channel * 2, all_channel, kernel_size=3, pad_mode="pad", padding=1)
        self.bnlast = nn.BatchNorm2d(all_channel)
        self.prelu = nn.ReLU()


        self.last_conv1 = nn.SequentialCell([
            nn.Conv2d(256+48, 256, kernel_size=3, stride=1, pad_mode="pad", padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, pad_mode="pad", padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 1, kernel_size=1, stride=1)]
        )
        self.last_conv2 = nn.SequentialCell([
            nn.Conv2d(256+48, 256, kernel_size=3, stride=1, pad_mode="pad", padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, pad_mode="pad", padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 1, kernel_size=1, stride=1)]
        )

        self.resize_bilinear = nn.ResizeBilinear()


    def construct(self, input1, input2, gt1):

        input_size = input1.shape[2:]
        size = input_size
        exemplar_layer1, exemplar = self.encoder(input1)
        query_layer1, query = self.encoder(input2)

        resize_bilinear = nn.ResizeBilinear()
        GT_DOWN = gt1
        size1 = (size[0] // 2, size[1] // 2)
        GT_DOWN = resize_bilinear(GT_DOWN, size1)
        size2 = (size1[0] // 2, size1[1] // 2)
        GT_DOWN = resize_bilinear(GT_DOWN, size2)
        size3 = (size2[0] // 2, size2[1] // 2)
        GT_DOWN = resize_bilinear(GT_DOWN, size3)

        GT_flat = GT_DOWN.view(GT_DOWN.shape[0], GT_DOWN.shape[1], -1)  # N,C,H*W

        fea_size = query.shape[2:]
        all_dim = fea_size[0] * fea_size[1]

        exemplar_flat = exemplar.view(-1, query.shape[1], all_dim)  # N,C,H*W  4,256,1024
        query_flat = query.view(-1, query.shape[1], all_dim) # 4,256,1024
        input_perm1 = (0, 2, 1)
        exemplar_t = ops.transpose(exemplar_flat, input_perm1)  # batch size x dim x num 4,1024,256
        exemplar_corr = self.linear_e(exemplar_t)  # 4,1024,256
        batmatmul = ops.BatchMatMul()
        A = batmatmul(exemplar_corr, query_flat)  # 4,1024,1024
        softmax = nn.Softmax(1)
        #A1 = mindspore.Parameter.clone(A)
        A1 = softmax(A)


        exemplar_flat = exemplar_flat * GT_flat
        query_att = batmatmul(exemplar_flat, A1)  #

        input2_att = query_att.view(-1, query.shape[1], fea_size[0], fea_size[1])
        input2_mask = self.gate(input2_att)
        input2_mask = self.gate_s(input2_mask)
        input2_att = input2_att * input2_mask
        op = ops.Concat(axis=1)
        input2_att = op((input2_att, query))
        input2_att = self.convlast(input2_att)
        input2_att = self.bnlast(input2_att)
        input2_att = self.prelu(input2_att)
        input2_att = resize_bilinear(input2_att, query_layer1.shape[2:])
        input2_att = op((input2_att, query_layer1))
        x2 = self.last_conv1(input2_att)
        x2_main = self.last_conv2(input2_att)
        x2 = resize_bilinear(x2, input_size)  # upsample to the size of input image, scale=8
        x2_main = resize_bilinear(x2_main, input_size)


        return x2, x2_main         # shape: NxCx

