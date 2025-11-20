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
from final_model import SSL_Model
from mindspore import Model, context
from mindspore.nn import BCEWithLogitsLoss
from mindspore.nn import MSELoss
from cos_dataset import GetVideoDatasetGenerator
from final_dataset import GetDatasetGenerator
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

parser.add_argument('--appearance_restore_from', type=str,
                    default='.\saliency_resnet50_-80_659.ckpt',
                    help='the pretrained resnet-50 on DUTS')

parser.add_argument('--motion_restore_from', type=str,
                    default='.\ResNet50_for_MindSpore_1.4.ckpt',
                    help='the pretrained resnet-50 with aspp on ImageNet')

parser.add_argument('--data_root', type=str, default="./data", help='Dataset path.')
parser.add_argument('--img_root', type=str, default="./data/train", help='Dataset path.')

args = parser.parse_args()
context.set_context(mode=context.PYNATIVE_MODE, device_target=args.device_target, save_graphs=False)


class MyBCELoss(LossBase):
    def __init__(self, reduction="mean"):
        super(MyBCELoss, self).__init__(reduction)
        self.bce_loss = nn.MSELoss()

    def construct(self, app_out, mot_out, fuse_out, gt, un_app_out, un_mot_out, un_fuse_out, pse_gt, static_out, static_gt):
        loss1 = self.bce_loss(app_out, gt)
        loss2 = self.bce_loss(mot_out, gt)
        loss3 = self.bce_loss(fuse_out, gt)
        unloss1 = self.bce_loss(un_app_out, pse_gt)
        unloss2 = self.bce_loss(un_mot_out, pse_gt)
        unloss3 = self.bce_loss(un_fuse_out, pse_gt)
        static_loss = self.bce_loss(static_out, static_gt)
        return self.get_loss(loss1) + 0.2 * self.get_loss(loss2) + self.get_loss(loss3) + \
                self.get_loss(unloss1) + 0.2 * self.get_loss(unloss2) + self.get_loss(unloss3) + \
               self.get_loss(static_loss)


class CustomWithLossCell(nn.Cell):
    def __init__(self, backbone, loss_fn):
        super(CustomWithLossCell, self).__init__(auto_prefix=False)
        self._backbone = backbone
        self._loss_fn = loss_fn

    def construct(self, image, gt, flow, pse_img, pse_gt, pse_flow, static_img, static_gt, static_flow):
        app_out, mot_out, fuse_out = self._backbone(image, flow)
        un_app_out, un_mot_out, un_fuse_out = self._backbone(pse_img, pse_flow)
        static_out = self._backbone(image, flow, True)

        return self._loss_fn(app_out, mot_out, fuse_out, gt, un_app_out,
                             un_mot_out, un_fuse_out, pse_gt, static_out, static_gt)


if __name__ == '__main__':
    epochs = args.epochs
    net = SSL_Model()
    app_param_dict = mindspore.load_checkpoint(args.appearance_restore_from)
    opt_param_dict = mindspore.load_checkpoint(args.motion_restore_from)
    stat_dict = {}
    for k, v in app_param_dict.items():
        newk = "app_branch." + k
        stat_dict[newk] = v
    for kk, vv in opt_param_dict.items():
        newkk = "mot_branch." + kk
        stat_dict[newkk] = vv
    param_not_load = mindspore.load_param_into_net(net, stat_dict)
    print(param_not_load)

    #loss = MSELoss()  #CPU下，但这边好像没加sigmoid
    #net_with_loss = nn.WithLossCell(net, loss)  #GPU下才能用

    #--------------------视频+图像数据集------------------------
    video_dataset_generator = GetDatasetGenerator(args.data_root, args.img_root, args.input_size, args.mode)
    video_dataset = mindspore.dataset.GeneratorDataset(list(video_dataset_generator), column_names=["image", "label", "flow",
                                                                                                    "pse_img",
                                                                                                    "pse_gt",
                                                                                                    "pse_flow",
                                                                                              "static_img",
                                                                                              "static_label",
                                                                                              "static_flow"],
                                                                                        num_parallel_workers=1)
    video_dataset = video_dataset.shuffle(buffer_size=5)
    video_dataset = video_dataset.batch(args.batch_size, drop_remainder=True)



    iters_per_epoch = video_dataset.get_dataset_size()
    milestone = [30 * iters_per_epoch, 50 * iters_per_epoch, 80 * iters_per_epoch]
    learning_rates = [1e-2, 1e-3, 1e-4]
    lr_iter = nn.piecewise_constant_lr(milestone, learning_rates)
    #opt = Adam(filter(lambda x: x.requires_grad, net.get_parameters()), learning_rate=lr_iter)


    loss = MyBCELoss()
    loss_net = CustomWithLossCell(net, loss)
    opt = SGD(params=net.trainable_params(), learning_rate=lr_iter, momentum=0.9, weight_decay=args.weight_decay,
              nesterov=True)
    model = ms.Model(network=loss_net, optimizer=opt)

    config_ck = CheckpointConfig(save_checkpoint_steps=200, keep_checkpoint_max=1)
    ckpoint_cb = ModelCheckpoint(prefix="saliency_resnet50_", directory="./", config=config_ck)
    loss_cb = LossMonitor()

    model.train(epochs, video_dataset, callbacks=[ckpoint_cb, loss_cb])




