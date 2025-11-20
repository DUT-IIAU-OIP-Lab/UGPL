import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
from src.resnet import resnet50 as resnet


class fusion(nn.Cell):
    def __init__(self):
        super(fusion, self).__init__()

        #self.squeeze_rgb = nn.AdaptiveAvgPool2d(1)
        self.channel_attention_rgb = nn.SequentialCell([
            nn.Conv2d(256, 256, 1),
            nn.ReLU(),
            nn.Sigmoid()])


        #self.squeeze_opt = nn.AdaptiveAvgPool2d(1)
        self.channel_attention_opt = nn.SequentialCell([
            nn.Conv2d(256, 256, 1),
            nn.ReLU(),
            nn.Sigmoid()])

        self.down_rgb_channel = nn.SequentialCell([
            nn.Conv2d(256, 256, 1),
            nn.BatchNorm2d(256),
            nn.ReLU()])

        self.down_opt_channel = nn.SequentialCell([
            nn.Conv2d(256, 256, 1),
            nn.BatchNorm2d(256),
            nn.ReLU()])

        self.spa_att1 = nn.Conv2d(256, 1, 1)
        self.spa_att2 = nn.Conv2d(256, 1, 1)
        self.spa_att3 = nn.Conv2d(256, 1, 1)
        self.spa_att4 = nn.Conv2d(256, 1, 1)


        self.last_conv = nn.SequentialCell([
            nn.Conv2d(512, 256, kernel_size=3, stride=1, pad_mode="pad", padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, pad_mode="pad", padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 128, kernel_size=3, stride=1, pad_mode="pad", padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 1, kernel_size=1, stride=1)]
        )


    def construct(self, x_RGB,x_OPT):
        x_RGB = self.down_rgb_channel(x_RGB)
        x_OPT = self.down_opt_channel(x_OPT)

        size1 = x_RGB.shape[2]
        avgpool1 = nn.AvgPool2d(kernel_size=size1, stride=1)
        rgb = self.channel_attention_rgb(avgpool1(x_RGB))

        rgb_CA = x_RGB * rgb.expand_as(x_RGB)
        rgb_SA = self.spa_att1(rgb_CA)
        rgb_CA_SA = rgb_CA * rgb_SA

        size2 = x_OPT.shape[2]
        avgpool2 = nn.AvgPool2d(kernel_size=size2, stride=1)
        opt = self.channel_attention_opt(avgpool2(x_OPT))

        opt_CA = x_OPT * opt.expand_as(x_OPT)
        opt_SA = self.spa_att2(opt_CA)
        opt_CA_SA = opt_CA * opt_SA

        softmax = nn.Softmax(1)
        norm_att = softmax(rgb + opt)

        norm_RGB = x_RGB * norm_att.expand_as(x_RGB)
        norm_RGB_SA = self.spa_att3(norm_RGB)
        norm_RGB_SA = norm_RGB * norm_RGB_SA

        norm_OPT = x_OPT * norm_att.expand_as(x_OPT)
        norm_OPT_SA = self.spa_att4(norm_OPT)
        norm_OPT_SA = norm_OPT * norm_OPT_SA

        final_rgb = rgb_CA_SA + norm_RGB_SA
        final_opt = opt_CA_SA + norm_OPT_SA

        op = ops.Concat(1)
        fuse_feature = op((final_rgb,final_opt))
        final_feature = self.last_conv(fuse_feature)

        return final_feature


class SSL_Model(nn.Cell):
    def __init__(self):
        super(SSL_Model, self).__init__()
        self.app_branch = resnet(1)
        self.mot_branch = resnet(1)
        self.fusion = fusion()
        self.resize_bilinear = nn.ResizeBilinear()

    def construct(self, img, flow, is_static=False):

        app_cat, app_out = self.app_branch(img)
        if is_static == True:
            app_out = self.resize_bilinear(app_out, img.shape[2:])
            return app_out

        mot_cat, mot_out = self.mot_branch(flow)
        fuse_out = self.fusion(app_cat, mot_cat)
        fuse_out = self.resize_bilinear(fuse_out, img.shape[2:])
        return app_out, mot_out, fuse_out

