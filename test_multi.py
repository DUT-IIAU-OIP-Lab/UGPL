import numpy as np
import argparse
import mindspore.numpy as nmp
import mindspore.dataset as ds
import mindspore.ops as ops
import mindspore.nn as nn
import mindspore as ms
from mindspore.nn import LossBase
from mindspore.common.initializer import Normal
from mindspore.train.callback import LossMonitor
from mindspore import context
from mindspore.ops import stop_gradient
from cos_dataset import GetVideoDatasetGenerator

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



class LinearNet(nn.Cell):
    """定义线性回归网络"""
    def __init__(self):
        super().__init__()
        #self.fc1 = nn.Dense(1, 1, Normal(0.02), Normal(0.02))
        #self.fc2 = nn.Dense(1, 1, Normal(0.02), Normal(0.02))
        self.conv1 = nn.Conv2d(3, 1, 1)
        self.conv2 = nn.Conv2d(3, 1, 1)

    def construct(self, x1, x2):
        return self.conv1(x1), self.conv2(x2)

def get_multilabel_data(num, w=2.0, b=3.0):
    """生成多标签数据，产生一组数据x对应两个标签y1和y2"""
    for _ in range(num):
        x1 = np.random.uniform(-10.0, 10.0, (16, 16))
        x2 = np.random.uniform(-10.0, 10.0, (16, 16))

        noise1 = np.random.normal(0, 1, (16, 16))
        noise2 = np.random.normal(-1, 1, (16, 16))
        y1 = x1 * w + b + noise1
        y2 = x2 * w + b + noise2
        yield np.array([x1]).astype(np.float32), np.array([y1]).astype(np.float32), np.array([x2]).astype(np.float32),  \
              np.array([y2]).astype(np.float32)


def create_multilabel_dataset(num_data, batch_size=16):
    """生成多标签数据集，一个数据data对应两个标签label1和label2"""
    dataset = ds.GeneratorDataset(list(get_multilabel_data(num_data)), column_names=['data1', 'label1', 'data2', 'label2'])
    dataset = dataset.batch(batch_size)
    return dataset

class L1LossForMultiLabel(LossBase):
    """自定义多标签损失函数"""

    def __init__(self, reduction="mean"):
        super(L1LossForMultiLabel, self).__init__(reduction)
        self.abs = ops.Abs()

    def construct(self, base1, base2, target1, target2):
        """输入有三个，分别为预测值base，真实值target1和target2"""
        x1 = self.abs(base1 - target1)
        x2 = self.abs(base2 - target2)
        return self.get_loss(x1) / 2 + self.get_loss(x2) / 2

class CustomWithLossCell(nn.Cell):
    """连接前向网络和损失函数"""

    def __init__(self, backbone, loss_fn):
        """输入有两个，前向网络backbone和损失函数loss_fn"""
        super(CustomWithLossCell, self).__init__(auto_prefix=False)
        self._backbone = backbone
        self._loss_fn = loss_fn

    def construct(self, data1, label1, data2, label2):
        output1, output2 = self._backbone(data1, data2)                 # 前向计算得到网络输出
        return self._loss_fn(output1, output2, label2)  # 得到多标签损失值

context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU", save_graphs=False)

#multi_train_dataset = create_multilabel_dataset(num_data=160)
video_dataset_generator = GetVideoDatasetGenerator(args.data_root, args.input_size, args.mode)
video_dataset = ms.dataset.GeneratorDataset(list(video_dataset_generator), column_names=['image', 'label',
                                                                                          'search_img',
                                                                                          'search_label'],
                                                                                    num_parallel_workers=1)
video_dataset = video_dataset.shuffle(buffer_size=5)
video_dataset = video_dataset.batch(args.batch_size, drop_remainder=True)
# 构建线性回归网络
net = LinearNet()
# 多标签损失函数
#loss = L1LossForMultiLabel()
loss = MyBCELoss()
# 连接线性回归网络和多标签损失函数
loss_net = CustomWithLossCell(net, loss)
opt = nn.Momentum(net.trainable_params(), learning_rate=0.005, momentum=0.9)

# 使用Model连接网络和优化器，此时Model内部不经过nn.WithLossCell
model = ms.Model(network=loss_net, optimizer=opt)
# 使用train接口进行模型训练
#model.train(epoch=1, train_dataset=multi_train_dataset, callbacks=[LossMonitor()])
model.train(epoch=1, train_dataset=video_dataset, callbacks=[LossMonitor()])