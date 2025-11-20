import os
import cv2
import numpy
import mindspore as ms
import mindspore.ops as ops
import mindspore.nn as nn
import mindspore.dataset.vision.py_transforms as py_vision
from PIL import Image
from mindspore.dataset.transforms.py_transforms import Compose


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


class GetDatasetGenerator:
    def __init__(self, data_root, img_root, input_size, mode):

        self.mode = mode
        self.input_size = input_size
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

        if self.mode == 'train':
            davis_fname = 'DAVIS/ImageSets/2016/train'
            fbms_fname = 'FBMS/ImageSets/train'

        else:
            davis_fname = 'DAVIS/ImageSets/2016/train'
            fbms_fname = 'FBMS/ImageSets/train'

            #  --------------------------davis 数据集分配---------------------------------

        video_lists = []
        labels = []
        flows = []

        pseudo_videos = []
        pseudo_labels = []
        pseudo_flows = []

        with open(os.path.join(data_root, davis_fname + '.txt')) as f:
            seqs = f.readlines()

            Annotations = '0-10'
            un_Annotations = '20PL-DF'

            for seq in seqs:
                #-----------------有真值部分-------------
                lab = numpy.sort(os.listdir(os.path.join(data_root, 'DAVIS', Annotations, seq.strip('\n'))))
                lab_path = list(
                    map(lambda x: os.path.join(data_root, 'DAVIS', Annotations, seq.strip(), x), lab))
                labels.extend(lab_path)

                for i in range(len(lab_path)):
                    flow_path = lab_path[i].replace(Annotations, 'raft_flow')
                    flow_path = flow_path.split('png')[0] + 'jpg'
                    flows.append(flow_path)

                    img_path = lab_path[i].replace(Annotations, 'JPEGImages')
                    img_path = img_path.split('png')[0] + 'jpg'
                    video_lists.append(img_path)

                # --------------伪标签部分--------------------
                pse_lab = numpy.sort(os.listdir(os.path.join(data_root, 'DAVIS', un_Annotations, seq.strip('\n'))))
                pse_lab_path = list(
                    map(lambda x: os.path.join(data_root, 'DAVIS', un_Annotations, seq.strip(), x), pse_lab))
                pseudo_labels.extend(pse_lab_path)

                for i in range(len(pse_lab_path)):
                    pse_flow_path = pse_lab_path[i].replace(un_Annotations, 'raft_flow')
                    pse_flow_path = pse_flow_path.split('png')[0] + 'jpg'
                    pseudo_flows.append(pse_flow_path)

                    img_path = pse_lab_path[i].replace(un_Annotations, 'JPEGImages')
                    img_path = img_path.split('png')[0] + 'jpg'
                    pseudo_videos.append(img_path)

        # -------- ---------------FBMS数据集分配--------------------------------

        with open(os.path.join(data_root, fbms_fname + '.txt')) as f:
            seqs = f.readlines()
            Annotations = 'Annotations'
            un_Annotations = '20PL-DF'

            for seq in seqs:

                lab = numpy.sort(
                    os.listdir(os.path.join(data_root, 'FBMS', Annotations, seq.strip('\n'))))
                lab_path = list(
                    map(lambda x: os.path.join(data_root, 'FBMS', Annotations, seq.strip(), x), lab))
                labels.extend(lab_path)

                for i in range(len(lab_path)):
                    flow_path = lab_path[i].replace(Annotations, 'raft_flow')
                    flow_path = flow_path.split('png')[0] + 'jpg'
                    flows.append(flow_path)

                    img_path = lab_path[i].replace(Annotations, 'JPEGImages')
                    img_path = img_path.split('png')[0] + 'jpg'
                    video_lists.append(img_path)

                pse_lab = numpy.sort(os.listdir(os.path.join(data_root, 'FBMS', un_Annotations, seq.strip('\n'))))
                pse_lab_path = list(
                    map(lambda x: os.path.join(data_root, 'FBMS', un_Annotations, seq.strip(), x), pse_lab))
                pseudo_labels.extend(pse_lab_path)

                for i in range(len(pse_lab_path)):
                    pse_flow_path = pse_lab_path[i].replace(un_Annotations, 'raft_flow')
                    pse_flow_path = pse_flow_path.split('png')[0] + 'jpg'
                    pseudo_flows.append(pse_flow_path)

                    img_path = pse_lab_path[i].replace(un_Annotations, 'JPEGImages')
                    img_path = img_path.split('png')[0] + 'jpg'
                    pseudo_videos.append(img_path)

        # -----------------------------DUTS数据集分配-------------------------------
        static_images = []
        static_labels = []

        with open(img_root + '/' + 'train.txt', 'r') as lines:  # 读取txt文件，里面都是图片的名字

            for line in lines:
                static_img_path = os.path.join(img_root + '/image-bp/' + line.strip() + '.jpg')
                static_images.append(static_img_path)
                static_label_path = os.path.join(img_root + '/mask-bp/' + line.strip() + '.png')
                static_labels.append(static_label_path)

        self.static_images = static_images
        self.static_labels = static_labels


        self.unsup_num = self.davis_train_num + self.fbms_train_num
        self.sup_num = len(video_lists)
        num1 = self.unsup_num // self.sup_num
        num2 = self.unsup_num % self.sup_num

        self.video_lists = video_lists * num1
        self.labels = labels * num1
        self.flows = flows * num1

        self.pse_video = pseudo_videos
        self.pse_gt = pseudo_labels
        self.pse_flow = pseudo_flows

        videonum = len(video_lists)
        #randperm = ops.Randperm(max_length=2 * videonum, pad=1)
        #n = ms.Tensor([videonum], dtype=ms.int32)
        #rand_indices = randperm(n)
        net = nn.Range(0, videonum - 1)
        rand_indices = net()
        new_indices = rand_indices[:num2]

        self.video_lists += [video_lists[i] for i in new_indices]
        self.labels += [labels[i] for i in new_indices]
        self.flows += [flows[i] for i in new_indices]

        self.img_transform = Compose([
            py_vision.Resize((self.input_size, self.input_size)),
            py_vision.ToTensor(),
            py_vision.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
        self.gt_transform = Compose([
            py_vision.Resize((self.input_size, self.input_size)),
            py_vision.ToTensor()])


    def __len__(self):
        return len(self.video_lists)

    def __getitem__(self, idx):

        img = self.video_lists[idx]
        label = self.labels[idx]
        video_flow = self.flows[idx]

        pse_img = self.pse_video[idx]
        pse_gt = self.pse_gt[idx]
        pse_flow = self.pse_flow[idx]

        image = cv2.imread(img)[:, :, ::-1].astype(numpy.uint8)
        label = cv2.imread(label, 0).astype(numpy.uint8)
        flow = cv2.imread(video_flow)[:, :, ::-1].astype(numpy.uint8)

        pse_img = cv2.imread(pse_img)[:, :, ::-1].astype(numpy.uint8)
        pse_gt = cv2.imread(pse_gt, 0).astype(numpy.uint8)
        pse_flow = cv2.imread(pse_flow)[:, :, ::-1].astype(numpy.uint8)

        img_idx1 = numpy.random.randint(1, len(self.static_images) - 1)
        static_img1 = self.static_images[img_idx1]
        static_label1 = self.static_labels[img_idx1]

        static_img1 = cv2.imread(static_img1)[:, :, ::-1].astype(numpy.uint8)
        static_label1 = cv2.imread(static_label1, 0).astype(numpy.uint8)
        static_flow1 = numpy.zeros(static_img1.shape, dtype=numpy.uint8)

        image, label, flow = self.randomcrop(image, label, flow)
        image, label, flow = self.randomflip(image, label, flow)

        image = Image.fromarray(image)
        label = Image.fromarray(label)
        flow = Image.fromarray(flow)

        image = self.img_transform(image)
        label = self.gt_transform(label)
        flow = self.img_transform(flow)

        pse_img, pse_gt, pse_flow = self.randomcrop(pse_img, pse_gt, pse_flow)
        pse_img, pse_gt, pse_flow = self.randomflip(pse_img, pse_gt, pse_flow)

        pse_img = Image.fromarray(pse_img)
        pse_gt = Image.fromarray(pse_gt)
        pse_flow = Image.fromarray(pse_flow)

        pse_img = self.img_transform(pse_img)
        pse_gt = self.gt_transform(pse_gt)
        pse_flow = self.img_transform(pse_flow)


        static_img1, static_label1, static_flow1 = self.randomcrop(static_img1, static_label1, static_flow1)
        static_img1, static_label1, static_flow1 = self.randomflip(static_img1, static_label1, static_flow1)

        static_img1 = Image.fromarray(static_img1)
        static_label1 = Image.fromarray(static_label1)
        static_flow1 = Image.fromarray(static_flow1)

        static_img1 = self.img_transform(static_img1)
        static_label1 = self.gt_transform(static_label1)
        static_flow1 = self.img_transform(static_flow1)

        return image[0], label[0], flow[0], pse_img[0], pse_gt[0], pse_flow[0], static_img1[0], static_label1[0], static_flow1[0]




