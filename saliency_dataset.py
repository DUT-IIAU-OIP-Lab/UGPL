import os
import cv2
import numpy
import mindspore.dataset.vision.py_transforms as py_vision
from PIL import Image
from mindspore.dataset.transforms.py_transforms import Compose


class RandomCrop(object):
    def __call__(self, image, mask):
        H, W, _ = image.shape
        randw = numpy.random.randint(W / 8)
        randh = numpy.random.randint(H / 8)
        offseth = 0 if randh == 0 else numpy.random.randint(randh)
        offsetw = 0 if randw == 0 else numpy.random.randint(randw)
        p0, p1, p2, p3 = offseth, H + offseth - randh, offsetw, W + offsetw - randw

        return image[p0:p1, p2:p3, :], mask[p0:p1, p2:p3]


class RandomFlip(object):
    def __call__(self, image, mask):
        if numpy.random.randint(2) == 0:
            return image[:, ::-1, :].copy(), mask[:, ::-1].copy()
        else:
            return image, mask


class GetDatasetGenerator:
    def __init__(self, img_root, gt_root, input_size, mode):
        self.mode = mode
        self.images = [img_root + f for f in os.listdir(img_root) if f.endswith('.jpg')]
        self.gts = [gt_root + f for f in os.listdir(gt_root) if f.endswith('.png')]
        self.images = sorted(self.images)
        self.gts = sorted(self.gts)
        self.size = len(self.images)

        self.input_size = input_size

        self.img_transform = Compose([
                                     py_vision.Resize((self.input_size, self.input_size)),
                                     py_vision.ToTensor(),
                                     py_vision.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
        self.gt_transform = Compose([
                                     py_vision.Resize((self.input_size,self.input_size)),
                                     py_vision.ToTensor()])

        self.randomcrop = RandomCrop()
        self.randomflip = RandomFlip()
        # self.normalize_op = C.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        # self.resize_op = C.Resize((input_size, input_size))  # interpolation default BILINEAR
        #rescale = 1.0 / 255.0
        #shift = 0.0
        #self.rescale_op = C.Rescale(rescale, shift)
        #self.changeswap_op = C.HWC2CHW()

    def __getitem__(self, index):
        img_path = self.images[index]
        gt_path = self.gts[index]
        #label_name = gt_path.split('\\')[-1]
        image = cv2.imread(img_path)[:, :, ::-1].astype(numpy.uint8)
        gt = cv2.imread(gt_path, 0).astype(numpy.uint8)

        shape = gt.shape
        #shape = numpy.asarray(shape)
        if self.mode == 'train':
            image, gt = self.randomcrop(image, gt)
            image, gt = self.randomflip(image, gt)

        image = Image.fromarray(image)
        gt = Image.fromarray(gt)

        image = self.img_transform(image)
        gt = self.gt_transform(gt)


        # gt = numpy.expand_dims(gt, axis=2)

        # image = self.resize_op(image)
        # image = self.rescale_op(image)
        # image = self.normalize_op(image)
        #
        # gt = self.resize_op(gt)
        # gt = self.rescale_op(gt)

        # image = self.changeswap_op(image)
        # gt = self.changeswap_op(gt)
        #gt = numpy.zeros((256, 256), dtype=numpy.float32)

        return image[0], gt[0], shape, index  #测试的时候
        #return image[0], gt[0]  #训练的时候

    def __len__(self):
        return len(self.images)
