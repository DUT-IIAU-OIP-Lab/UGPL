import os
import random
import numpy as np
import cv2
import mindspore
from mindspore import Tensor
from mindspore.nn import Metric
from mindspore.nn import rearrange_inputs
import argparse
import mindspore.nn as nn
import mindspore.dataset
import mindspore.ops as ops

from src.resnet import resnet50
from mindspore import Model, context
from mindspore import load_checkpoint, load_param_into_net
from mindspore.nn import MSELoss
from saliency_dataset import GetDatasetGenerator
parser = argparse.ArgumentParser(description='Image classification')

parser.add_argument('--device_target', type=str, default="CPU", help='Device choice Ascend or GPU')
parser.add_argument('--do_train', type=bool, default=True, help='Do train or not.')
parser.add_argument('--do_eval', type=bool, default=False, help='Do eval or not.')
parser.add_argument('--lr', type=float, default=1e-3, help='learning rate.')
parser.add_argument('--num_classes', type=int, default=1, help='learning rate.')
parser.add_argument('--input_size', type=int, default=448, help='image size of training data.')
parser.add_argument('--mode', type=str, default="test", help='train or test.')
parser.add_argument('--batch_size', type=int, default=1, help='Batch size.')
parser.add_argument('--dataset_path', type=str, default="E:\\GitSpace\\NIPS\\data\\", help='Dataset path.')

args = parser.parse_args()
context.set_context(mode=context.PYNATIVE_MODE, device_target=args.device_target, save_graphs=False)

class MyMAE(Metric):

    def __init__(self):
        super(MyMAE, self).__init__()
        self.clear()

    def clear(self):
        """Clears the internal evaluation result."""
        self._abs_error_sum = 0
        self._samples_num = 0
        self._sigmoid = nn.Sigmoid()

    @rearrange_inputs
    def update(self, *inputs):
        if len(inputs) != 2:
            raise ValueError('Mean absolute error need 2 inputs (y_pred, y), but got {}'.format(len(inputs)))
        y_pred = self._convert_data(inputs[0])  #Convert data type to numpy array.
        y_pred = Tensor(y_pred)
        y_pred = self._sigmoid(y_pred)
        y_pred = y_pred.asnumpy()
        y = self._convert_data(inputs[1])
        abs_error_sum = np.abs(y.reshape(y_pred.shape) - y_pred)
        self._abs_error_sum += abs_error_sum.sum()
        self._samples_num += y.shape[0] * y.shape[1] * y.shape[2] * y.shape[3]

    def eval(self):
        if self._samples_num == 0:
            raise RuntimeError('Total samples num must not be 0.')
        return self._abs_error_sum / self._samples_num

if __name__ == '__main__':
    net = resnet50(args.num_classes)
    net.set_train(False)
    img_root = args.dataset_path + args.mode + "\\image\\"
    gt_root = args.dataset_path + args.mode + "\\mask\\"
    save_path = args.dataset_path + args.mode + "\\predict\\"
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    dataset_generator = GetDatasetGenerator(img_root, gt_root, args.input_size, args.mode)
    gt_path = dataset_generator.gts
    dataset = mindspore.dataset.GeneratorDataset(list(dataset_generator), column_names=["image", "gt", "shape", "index"],
                                                 shuffle=False, num_parallel_workers=1)

    dataset_test = dataset.batch(args.batch_size, drop_remainder=False)

    param_dict = load_checkpoint("saliency_resnet50_-80_659.ckpt")
    # 将参数加载到网络中
    load_param_into_net(net, param_dict)
    #model = Model(net)

    # 调用eval()进行推理
    #mae = model.eval(dataset_eval)
    #调用predict进行测试
    for image_index, data in enumerate(dataset_test.create_dict_iterator(num_epochs=1)):
        print('current image index is {:04d}'.format(image_index))
        #test_Data = dataset_test.create_dict_iterator()
        #data = next(test_Data)
        name = gt_path[data["index"]].split('\\')[-1]
        final_save = save_path + name
        shape = data["shape"][0].asnumpy()
        #print(shape[0])
        #print(shape[1])
        size = (int(shape[0]), int(shape[1]))

        output = net(data["image"])
        sigmoid = nn.Sigmoid()
        output = sigmoid(output)
        resize_bilinear = ops.ResizeBilinear(size)
        output = resize_bilinear(output)[0][0]
        output = output * 255
        output = output.asnumpy()
        cv2.imwrite(final_save, np.round(output))







