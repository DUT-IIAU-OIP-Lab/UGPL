import os
import random
import argparse
import mindspore as ms
import mindspore.nn as nn
import mindspore.dataset
from mindspore.nn import LossBase
import mindspore.ops as ops
import mindspore.numpy as nmp
from mindspore.nn import SGD
from mindspore.ops import stop_gradient
#from src.resnet import resnet50
from src.COS import CoattentionModel
from mindspore import Model, context
from mindspore.nn import BCEWithLogitsLoss
from mindspore.nn import MSELoss
from cos_dataset import GetVideoDatasetGenerator
from cos_dataset import GetImageDatasetGenerator
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor


parser = argparse.ArgumentParser(description='Image classification')

parser.add_argument('--device_target', type=str, default="CPU", help='Device choice Ascend or GPU')
parser.add_argument('--do_train', type=bool, default=True, help='Do train or not.')
parser.add_argument('--do_eval', type=bool, default=False, help='Do eval or not.')

parser.add_argument('--lr', type=float, default=1e-2, help='learning rate.')
parser.add_argument('--weight_decay', type=float, default=5e-4, help='learning rate.')
parser.add_argument('--num_classes', type=int, default=1, help='learning rate.')

parser.add_argument('--input_size', type=int, default=256, help='image size of training data.')
parser.add_argument('--epochs', type=int, default=80, help='Epoch size.')
parser.add_argument('--mode', type=str, default="train", help='train or test.')
parser.add_argument('--batch_size', type=int, default=4, help='Batch size.')
parser.add_argument('--save_path', type=str, default="", help='The directory used to save checkpoint.')

parser.add_argument('--checkpoint_path', type=str, default=".\saliency_resnet50_-80_659.ckpt", help='CheckPoint file path.')
parser.add_argument('--data_root', type=str, default="./data", help='Dataset path.')
parser.add_argument('--img_root', type=str, default="./data/train", help='Dataset path.')

args = parser.parse_args()
context.set_context(mode=context.PYNATIVE_MODE, device_target=args.device_target, save_graphs=False)

def ownMinMax(x):
    B,C,H,W = x.shape
    norm_list = []
    expand_dims = ops.ExpandDims()
    op = ops.Concat(0)
    for i in range(B):
        img = x[i,0,:,:]
        min = img.min()
        max = img.max()
        dis = max - min
        norm_img = (img - min) / dis
        norm_img = 1 - norm_img
        norm_img = expand_dims(norm_img, 0)
        norm_list.append(norm_img)
    norm_tensor = op(norm_list)
    norm_tensor = expand_dims(norm_tensor, 1)
    norm_tensor = stop_gradient(norm_tensor)
    return norm_tensor

def make_weight(pre, label):
    pre = stop_gradient(pre)
    loss = nn.MSELoss(reduction='none')
    wbce_per = loss(pre, label)

    wbce_per = ownMinMax(wbce_per)
    wbce_per = 1 - wbce_per

    weight = nmp.where(wbce_per > 0.03, 1, 0)
    #return weight.float()
    return weight

def structure_loss(pred, mask, weight):  # 两个都是32*1*352*352
    # 之前写损失的时候完全就是把一个batch当成一张图片看的。。。。。
    #weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)  # 32*1*352*352
    # 这里的weit是论文中的αij，那个除法用avg_pool代替了，另外卷积核31也是因为需要考虑周围的像素值。对应eqn(4)
    weit = 1 + 5 * weight
    loss = nn.MSELoss()
    wbce = loss(pred, mask)  # tensor，标量
    wbce = (weit * wbce).sum(axis=(2, 3)) / weit.sum(axis=(2, 3))  # sum里的参数是dim，可能主体是tensor的缘故, 32 * 1
    sigmoid = nn.Sigmoid()
    pred = sigmoid(pred)
    inter = ((pred * mask) * weit).sum(axis=(2, 3))  # eqn(5)分子的乘上αij的那部分
    union = ((pred + mask) * weit).sum(axis=(2, 3))  # eqn(5)分母的乘上αij的那部分
    wiou = 1 - (inter + 1) / (union - inter + 1)  # eqn(5)完整的式子，同样是32 * 1
    # a = (wbce+wiou).mean()  # 一个tensor，标量
    return (wbce + wiou).mean()


class MyBCELoss(LossBase):
    def __init__(self, reduction="mean"):
        super(MyBCELoss, self).__init__(reduction)
        self.bce_loss = nn.MSELoss()

    def construct(self, logits1, logits2, label2):
        weight = make_weight(logits1, label2)
        loss1 = self.bce_loss(logits1, label2)
        loss2 = structure_loss(logits2, label2, weight)
        return self.get_loss(loss1) + self.get_loss(loss2)

class CustomWithLossCell(nn.Cell):
    def __init__(self, backbone, loss_fn):
        super(CustomWithLossCell, self).__init__(auto_prefix=False)
        self._backbone = backbone
        self._loss_fn = loss_fn

    def construct(self, logits1, label1, logits2, label2):
        out2, out2_main = self._backbone(logits1, logits2, label1)
        return self._loss_fn(out2, out2_main, label2)


if __name__ == '__main__':
    epochs = args.epochs
    net = CoattentionModel(args.num_classes)
    param_dict = mindspore.load_checkpoint(args.checkpoint_path)
    stat_dict = {}
    for k, v in param_dict.items():
        newk = "encoder." + k
        stat_dict[newk] = v
    param_not_load = mindspore.load_param_into_net(net, stat_dict)
    print(param_not_load)

    #loss = MSELoss()  #CPU下，但这边好像没加sigmoid
    #net_with_loss = nn.WithLossCell(net, loss)  #GPU下才能用
    #--------------------视频数据集------------------------
    video_dataset_generator = GetVideoDatasetGenerator(args.data_root, args.input_size, args.mode)
    video_dataset = mindspore.dataset.GeneratorDataset(list(video_dataset_generator), column_names=["image", "label",
                                                                                              "search_img",
                                                                                              "search_label"],
                                                                                        num_parallel_workers=1)
    video_dataset = video_dataset.shuffle(buffer_size=5)
    video_dataset = video_dataset.batch(args.batch_size, drop_remainder=True)



    #------------------图像数据集----------------------
    image_dataset_generator = GetImageDatasetGenerator(args.img_root, args.input_size, args.mode)
    img_dataset = mindspore.dataset.GeneratorDataset(list(image_dataset_generator), column_names=[
                                                                                              "static_img1",
                                                                                              "static_label2",
                                                                                                "static_img1",
                                                                                                "static_label2"],
                                                                                       num_parallel_workers=1)
    img_dataset = img_dataset.shuffle(buffer_size=5)
    img_dataset = img_dataset.batch(args.batch_size, drop_remainder=True)

    iters_per_epoch = video_dataset.get_dataset_size()
    milestone = [30 * iters_per_epoch, 50 * iters_per_epoch, 80 * iters_per_epoch]
    learning_rates = [1e-2, 1e-3, 1e-4]
    lr_iter = nn.piecewise_constant_lr(milestone, learning_rates)
    #opt = Adam(filter(lambda x: x.requires_grad, net.get_parameters()), learning_rate=lr_iter)

    for i in range(iters_per_epoch):
        #video_Data = video_dataset.create_dict_iterator()
        #data = next(video_dataset)
        if i % 3 == 0:

            loss = MSELoss()
            opt = SGD(params=net.trainable_params(), learning_rate=lr_iter, momentum=0.9,
                      weight_decay=args.weight_decay, nesterov=True)
            model = Model(net, loss, opt)
            config_ck = CheckpointConfig(save_checkpoint_steps=200, keep_checkpoint_max=1)
            ckpoint_cb = ModelCheckpoint(prefix="saliency_resnet50_", directory=".\\", config=config_ck)
            loss_cb = LossMonitor()

            model.train(epochs, img_dataset, callbacks=[ckpoint_cb, loss_cb])

        else:
            loss = MyBCELoss()
            loss_net = CustomWithLossCell(net, loss)
            opt = SGD(params=net.trainable_params(), learning_rate=lr_iter, momentum=0.9, weight_decay=args.weight_decay,
                      nesterov=True)
            model = ms.Model(network=loss_net, optimizer=opt)

            config_ck = CheckpointConfig(save_checkpoint_steps=200, keep_checkpoint_max=1)
            ckpoint_cb = ModelCheckpoint(prefix="saliency_resnet50_", directory="./", config=config_ck)
            loss_cb = LossMonitor()

            model.train(epochs, video_dataset, callbacks=[ckpoint_cb, loss_cb])




