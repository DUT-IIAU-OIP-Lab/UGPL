import os
import random
import argparse
import mindspore as ms
import mindspore.nn as nn
import mindspore.dataset

from mindspore.nn import Adam
from mindspore.nn import SGD
#from src.resnet import resnet50
from src.resnet import resnet50 as resnet
from mindspore import Model, context
from mindspore.nn import BCEWithLogitsLoss
from mindspore.nn import MSELoss
from saliency_dataset import GetDatasetGenerator
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor
from mindspore.communication.management import init, get_rank, get_group_size
#from src.initializer import default_recurisive_init, load_yolov5_params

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

parser.add_argument('--checkpoint_path', type=str, default=None, help='CheckPoint file path.')
parser.add_argument('--dataset_path', type=str, default=".\\data\\", help='Dataset path.')

args = parser.parse_args()
context.set_context(mode=context.PYNATIVE_MODE, device_target=args.device_target, save_graphs=False)



if __name__ == '__main__':
    epochs = args.epochs
    net = resnet(args.num_classes)
    param_dict = mindspore.load_checkpoint(".\ResNet50_for_MindSpore_1.4.ckpt")
    param_not_load = mindspore.load_param_into_net(net, param_dict)
    print(param_not_load)

    loss = MSELoss()  #CPU下，但这边好像没加sigmoid
    #net_with_loss = nn.WithLossCell(net, loss)  #GPU下才能用

    img_root = args.dataset_path + args.mode + "\\image\\"
    gt_root = args.dataset_path + args.mode + "\\mask\\"
    dataset_generator = GetDatasetGenerator(img_root, gt_root, args.input_size, args.mode)
    dataset = mindspore.dataset.GeneratorDataset(list(dataset_generator), column_names=["image", "gt"],num_parallel_workers=1)

    dataset = dataset.shuffle(buffer_size=5)
    dataset = dataset.batch(args.batch_size, drop_remainder=True)

    iters_per_epoch = dataset.get_dataset_size()
    milestone = [30 * iters_per_epoch, 50 * iters_per_epoch, 80 * iters_per_epoch]
    learning_rates = [1e-3, 1e-4, 1e-5]
    lr_iter = nn.piecewise_constant_lr(milestone, learning_rates)
    #opt = Adam(filter(lambda x: x.requires_grad, net.get_parameters()), learning_rate=lr_iter)
    opt = SGD(params=net.trainable_params(), learning_rate=lr_iter, momentum=0.9, weight_decay=args.weight_decay, nesterov=True)
    model = Model(net, loss, opt)


    config_ck = CheckpointConfig(save_checkpoint_steps=200, keep_checkpoint_max=1)
    ckpoint_cb = ModelCheckpoint(prefix="saliency_resnet50_", directory=".\\", config=config_ck)
    loss_cb = LossMonitor()

    model.train(epochs, dataset, callbacks=[ckpoint_cb, loss_cb])



