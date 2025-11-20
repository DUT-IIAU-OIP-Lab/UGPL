import torch
import getopt
import math
import numpy
import os
import cv2
import PIL
import PIL.Image
import sys
import argparse
import imgviz
import flow_vis
import torchvision.transforms as transforms
from torch.utils.data import Dataset
from torch.utils import data
from PIL import Image


class RandomCrop(object):
    def __call__(self, image, mask, flow):
        H, W, _ = image.shape
        randw = numpy.random.randint(W / 8)
        randh = numpy.random.randint(H / 8)
        offseth = 0 if randh == 0 else numpy.random.randint(randh)
        offsetw = 0 if randw == 0 else numpy.random.randint(randw)
        p0, p1, p2, p3 = offseth, H + offseth - randh, offsetw, W + offsetw - randw
        if mask is None and flow is not None:
            return image[p0:p1, p2:p3, :], flow[p0:p1, p2:p3, :]
        elif flow is None and mask is not None:
            return image[p0:p1, p2:p3, :], mask[p0:p1, p2:p3]
        elif flow is None and mask is None:
            return image[p0:p1, p2:p3, :]
        else:
            return image[p0:p1, p2:p3, :], mask[p0:p1, p2:p3], flow[p0:p1, p2:p3, :]


class RandomFlip(object):
    def __call__(self, image, mask, flow):
        if numpy.random.randint(2) == 0:
            if mask is None and flow is not None:
                return image[:, ::-1, :].copy(), flow[:, ::-1, :].copy()
            elif flow is None and mask is not None:
                return image[:, ::-1, :].copy(), mask[:, ::-1].copy()
            elif flow is None and mask is None:
                return image[:, ::-1, :].copy()
            else:
                return image[:, ::-1, :].copy(), mask[:, ::-1].copy(), flow[:, ::-1, :].copy()
        else:
            if mask is None and flow is not None:
                return image, flow
            elif flow is None and mask is not None:
                return image, mask
            elif flow is None and mask is None:
                return image
            else:
                return image, mask, flow


class PairwiseImg(Dataset):
    def __init__(self, train=True,
                 inputsize=448,
                 data_root='F:\\pycharm projects2\MGA\\dataset',
                 img_path='F:\pycharm projects\CPD_initial\TwoDSOD\DUTS-TRAIN',
                 seq_name=None,
                 is_pseudo=False):

        self.train = train
        self.inputsize = inputsize
        self.data_root = data_root
        self.img_path = img_path
        self.seq_name = seq_name
        self.is_pseudo = is_pseudo

        self.randomcrop = RandomCrop()
        self.randomflip = RandomFlip()

        # ----------20% pseudo labels---------------
        self.davis_train_num = 415
        self.fbms_train_num = 1227

        # ----------50% pseudo labels---------------
        #self.davis_train_num = 1033
        #self.fbms_train_num = 3274

        # ----------90% pseudo labels---------------
        #self.davis_train_num = 1864
        #self.fbms_train_num = 6201

        if self.train:
            davis_fname = 'DAVIS\\ImageSets\\2016\\train'
            davsod_fname = 'DAVSOD\\ImageSets\\train'
            fbms_fname = 'FBMS\\ImageSets\\train'
        else:
            davis_fname = 'DAVIS\\ImageSets\\2016\\val'
            davsod_fname = 'DAVSOD\\ImageSets\\test'
            fbms_fname = 'FBMS\\ImageSets\\test'

        if self.seq_name is None:  # 所有的数据集都参与训练
            #  --------------------------davis 数据集分配---------------------------------

            with open(os.path.join(data_root, davis_fname + '.txt')) as f:
                seqs = f.readlines()
                video_list = []
                labels = []
                flows = []
                # confidence = []
                if self.train:
                    if self.is_pseudo == False:
                        Annotations = '0-10'
                    else:
                        Annotations = '20PL-DF'

                else:
                    Annotations = 'Annotations'
                for seq in seqs:
                    lab = numpy.sort(os.listdir(os.path.join(data_root, 'DAVIS', Annotations, seq.strip('\n'))))
                    lab_path = list(
                        map(lambda x: os.path.join(data_root, 'DAVIS', Annotations, seq.strip(), x), lab))
                    labels.extend(lab_path)

                    for i in range(len(lab_path)):
                        flow_path = lab_path[i].replace(Annotations, 'raft_flow')
                        flow_path = flow_path.split('.')[0] + '.jpg'
                        flows.append(flow_path)

                        img_path = lab_path[i].replace(Annotations, 'JPEGImages')
                        img_path = img_path.split('.')[0] + '.jpg'
                        video_list.append(img_path)

                        # confidence_path = lab_path[i].replace(Annotations, 'loss_numpy+bina')
                        # confidence_path = confidence_path.split('.')[0] + '.npy'
                        # confidence.append(confidence_path)

            # -------- ---------------FBMS数据集分配--------------------------------

            with open(os.path.join(data_root, fbms_fname + '.txt')) as f:
                seqs = f.readlines()
                if self.train == False:
                    video_list = []
                    labels = []
                    flows = []
                    # confidence = []
                if self.train:
                    if self.is_pseudo == False:
                        Annotations = '0-10'
                    else:
                        Annotations = '20PL-DF'
                else:
                    Annotations = 'Annotations'

                for seq in seqs:
                    if self.train:
                        lab = numpy.sort(
                            os.listdir(os.path.join(data_root, 'FBMS', Annotations, seq.strip('\n'))))
                        lab_path = list(
                            map(lambda x: os.path.join(data_root, 'FBMS', Annotations, seq.strip(), x), lab))
                        labels.extend(lab_path)

                        for i in range(len(lab_path)):
                            flow_path = lab_path[i].replace(Annotations, 'raft_flow')
                            flow_path = flow_path.split('.')[0] + '.jpg'
                            flows.append(flow_path)

                            img_path = lab_path[i].replace(Annotations, 'JPEGImages')
                            img_path = img_path.split('.')[0] + '.jpg'
                            video_list.append(img_path)

                            # confidence_path = lab_path[i].replace(Annotations, 'loss_numpy+bina')
                            # confidence_path = confidence_path.split('.')[0] + '.npy'
                            # confidence.append(confidence_path)

                    else:

                        """
                        img = numpy.sort(
                            os.listdir(os.path.join(data_root, 'FBMS', 'JPEGImages', seq.strip('\n'))))
                        img_path = list(
                            map(lambda x: os.path.join(data_root, 'FBMS', 'JPEGImages', seq.strip(), x), img))
                        video_list.extend(img_path)

                        flow = numpy.sort(
                            os.listdir(os.path.join(data_root, 'FBMS', 'raft_flow', seq.strip('\n'))))
                        flow_path = list(
                            map(lambda x: os.path.join(data_root, 'FBMS', 'raft_flow', seq.strip(), x), flow))
                        flows.extend(flow_path)
                        """

                        Annotations = 'Annotations'
                        lab = numpy.sort(
                            os.listdir(os.path.join(data_root, 'FBMS', Annotations, seq.strip('\n'))))
                        lab_path = list(
                            map(lambda x: os.path.join(data_root, 'FBMS', Annotations, seq.strip(), x), lab))
                        labels.extend(lab_path)

                        for i in range(len(lab_path)):
                            flow_path = lab_path[i].replace(Annotations, 'raft_flow')
                            flow_path = flow_path.split('.')[0] + '.jpg'
                            flows.append(flow_path)

                            img_path = lab_path[i].replace(Annotations, 'JPEGImages')
                            img_path = img_path.split('.')[0] + '.jpg'
                            video_list.append(img_path)

                            # confidence_path = lab_path[i].replace(Annotations, 'loss_numpy+bina')
                            # confidence_path = confidence_path.split('.')[0] + '.npy'
                            # confidence.append(confidence_path)

            # -----------------------------DUTS数据集分配-------------------------------
            if self.is_pseudo == False:
                with open(self.img_path + '/' + 'train.txt', 'r') as lines:  # 读取txt文件，里面都是图片的名字
                    # a = isinstance(lines, Iterator) 这个代码应该挺有用的，判断这个对象是否是迭代器，不过需要import Iterator
                    static_images = []
                    static_labels = []
                    # static_confidence = []
                    for line in lines:
                        # strip() 方法用于移除字符串头尾指定的字符（默认为空格或换行符）或字符序列。static_images.append(line.strip())
                        static_img_path = os.path.join(self.img_path + '/image/' + line.strip() + '.jpg')
                        static_images.append(static_img_path)
                        static_label_path = os.path.join(self.img_path + '/mask/' + line.strip() + '.png')
                        static_labels.append(static_label_path)

                        # static_confidence_path = os.path.join(self.img_path + '/loss_numpy+bina/' + line.strip() + '.npy')
                        # static_confidence.append(static_confidence_path)

                self.static_images = static_images
                self.static_labels = static_labels
            # self.static_confidences = static_confidence

            if self.is_pseudo == False and self.train == True:
                self.unsup_num = self.davis_train_num + self.fbms_train_num
                self.sup_num = len(video_list)
                num1 = self.unsup_num // self.sup_num
                num2 = self.unsup_num % self.sup_num

                self.video_list = video_list * num1
                self.labels = labels * num1
                self.flows = flows * num1

                rand_indices = torch.randperm(len(video_list) - 1).tolist()
                new_indices = rand_indices[:num2]

                self.video_list += [video_list[i] for i in new_indices]
                self.labels += [labels[i] for i in new_indices]
                self.flows += [flows[i] for i in new_indices]
            else:

                self.video_list = video_list
                self.labels = labels
                self.flows = flows


        self.img_transform = transforms.Compose([
            transforms.Resize((self.inputsize, self.inputsize)),  # 把图片resize成256*256大小
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        self.gt_transform = transforms.Compose([
            transforms.Resize((self.inputsize, self.inputsize)),
            transforms.ToTensor()])
        self.colorjitter = transforms.Compose(
            [transforms.ColorJitter(brightness=.4, contrast=.4, saturation=.4, hue=.4)])

    def __len__(self):
        return len(self.video_list)

    def __getitem__(self, idx):

        img = self.video_list[idx]
        # if self.train:
        label = self.labels[idx]
        video_flow = self.flows[idx]

        image = cv2.imread(img)[:, :, ::-1].astype(numpy.uint8)
        # if self.train:
        label = cv2.imread(label, 0).astype(numpy.uint8)
        flow = cv2.imread(video_flow)[:, :, ::-1].astype(numpy.uint8)

        if self.is_pseudo == False:
            img_idx1 = numpy.random.randint(1, len(self.static_images) - 1)

            static_img1 = self.static_images[img_idx1]
            static_label1 = self.static_labels[img_idx1]
            # static_name = static_img1.split('/')[-1].split('.')[0] + '.png'

            static_img1 = cv2.imread(static_img1)[:, :, ::-1].astype(numpy.uint8)
            static_label1 = cv2.imread(static_label1, 0).astype(numpy.uint8)
            static_flow1 = numpy.zeros(static_img1.shape, dtype=numpy.uint8)

            img_idx2 = numpy.random.randint(1, len(self.static_images) - 1)

            static_img2 = self.static_images[img_idx2]
            static_label2 = self.static_labels[img_idx2]
            # static_name = static_img1.split('/')[-1].split('.')[0] + '.png'

            static_img2 = cv2.imread(static_img2)[:, :, ::-1].astype(numpy.uint8)
            static_label2 = cv2.imread(static_label2, 0).astype(numpy.uint8)
            static_flow2 = numpy.zeros(static_img2.shape, dtype=numpy.uint8)

        if self.train == True:

            # video_confidence = self.confidences[idx]
            # static_confidence = self.static_confidences[img_idx]

            # video_confidence = numpy.load(video_confidence)
            # static_confidence = numpy.load(static_confidence)

            # image, label, flow, video_confidence = self.randomcrop(image, label, flow, video_confidence)
            # image, label, flow, video_confidence = self.randomflip(image, label, flow, video_confidence)

            # static_img, static_label, static_flow, static_confidence = self.randomcrop(static_img, static_label, static_flow, static_confidence)
            # static_img, static_label, static_flow, static_confidence = self.randomflip(static_img, static_label, static_flow, static_confidence)

            image, label, flow = self.randomcrop(image, label, flow)
            image, label, flow = self.randomflip(image, label, flow)

            image = Image.fromarray(image)
            label = Image.fromarray(label)
            flow = Image.fromarray(flow)
            # video_confidence = Image.fromarray(video_confidence)
            # static_confidence = Image.fromarray(static_confidence)
            # image = self.colorjitter(image)
            # static_img = self.colorjitter(static_img)

            image = self.img_transform(image)
            label = self.gt_transform(label)
            flow = self.img_transform(flow)
            # video_confidence = self.gt_transform(video_confidence)

            if self.is_pseudo == False:
                static_img1, static_label1, static_flow1 = self.randomcrop(static_img1, static_label1, static_flow1)
                static_img1, static_label1, static_flow1 = self.randomflip(static_img1, static_label1, static_flow1)

                static_img1 = Image.fromarray(static_img1)
                static_label1 = Image.fromarray(static_label1)
                static_flow1 = Image.fromarray(static_flow1)

                static_img1 = self.img_transform(static_img1)
                static_label1 = self.gt_transform(static_label1)
                static_flow1 = self.img_transform(static_flow1)
                # static_confidence = self.gt_transform(static_confidence)

                static_img2, static_label2, static_flow2 = self.randomcrop(static_img2, static_label2, static_flow2)
                static_img2, static_label2, static_flow2 = self.randomflip(static_img2, static_label2, static_flow2)

                static_img2 = Image.fromarray(static_img2)
                static_label2 = Image.fromarray(static_label2)
                static_flow2 = Image.fromarray(static_flow2)

                static_img2 = self.img_transform(static_img2)
                static_label2 = self.gt_transform(static_label2)
                static_flow2 = self.img_transform(static_flow2)

            if self.is_pseudo == False:
                sample = {'video_image': image, 'video_gt': label, 'video_flow': flow,
                          'static_img1': static_img1, 'static_gt1': static_label1, 'static_flow1': static_flow1,
                          'static_img2': static_img2, 'static_gt2': static_label2, 'static_flow2': static_flow2}
            else:
                sample = {'video_image': image, 'video_gt': label, 'video_flow': flow}

            # sample = {'video_image': image, 'video_gt': label, 'video_flow': flow}
            return sample

        else:
            label_name = self.labels[idx].split('\\')[-2] + '\\' + self.labels[idx].split('\\')[-1]
            # label_name = self.video_list[idx].split('\\')[-2] + '\\' + self.video_list[idx].split('\\')[-1]

            label_name = label_name.split('.')[0] + '.png'
            shape = image.shape
            # shape = static_img.shape
            shape = shape[:2]

            image = Image.fromarray(image)
            label = Image.fromarray(label)
            flow = Image.fromarray(flow)
            """
            static_img = Image.fromarray(static_img)
            static_label = Image.fromarray(static_label)
            static_flow = Image.fromarray(static_flow)
            """
            image = self.img_transform(image)
            label = self.gt_transform(label)
            flow = self.img_transform(flow)
            """
            static_img = self.img_transform(static_img)
            static_label = self.gt_transform(static_label)
            static_flow = self.img_transform(static_flow)
            """
            return image, label, flow, shape, label_name
            # return shape, static_name,static_img,static_flow, static_label




