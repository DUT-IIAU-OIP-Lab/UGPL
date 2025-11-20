import os
import cv2
import numpy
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


class GetVideoDatasetGenerator:
    def __init__(self, data_root, input_size, mode):
        self.mode = mode

        self.input_size = input_size
        self.randomcrop = RandomCrop()
        self.randomflip = RandomFlip()

        if self.mode == 'train':
            davis_fname = 'DAVIS/ImageSets/2016/train'
            fbms_fname = 'FBMS/ImageSets/train'

        else:
            davis_fname = 'DAVIS/ImageSets/2016/train'
            fbms_fname = 'FBMS/ImageSets/train'

        if self.mode == 'train':
            #----------------------DAVIS 数据集分配----------------------------
            with open(os.path.join(data_root, davis_fname + '.txt')) as f:
                seqs = f.readlines()
                video_list = []
                labels = []
                Index = {}

                Annotations = '0-10'

                for seq in seqs:
                    start_num = len(labels)
                    lab = numpy.sort(os.listdir(os.path.join(data_root, 'DAVIS', Annotations, seq.strip('\n'))))
                    lab_path = list(
                        map(lambda x: os.path.join(data_root, 'DAVIS', Annotations, seq.strip(), x), lab))
                    labels.extend(lab_path)
                    end_num = len(labels)
                    Index[seq.strip('\n')] = numpy.array([start_num, end_num])
                    for i in range(len(lab_path)):
                        img_path = lab_path[i].replace(Annotations, 'JPEGImages')
                        img_path = img_path.split('png')[0] + 'jpg'
                        video_list.append(img_path)

            # -----------------------FBMS数据集分配--------------------------------
            with open(os.path.join(data_root, fbms_fname + '.txt')) as f:
                seqs = f.readlines()

                # Annotations = 'Annotations' + '+20PL-BCE'
                Annotations = 'Annotations'

                for seq in seqs:
                    start_num = len(labels)

                    lab = numpy.sort(
                        os.listdir(os.path.join(data_root, 'FBMS', Annotations, seq.strip('\n'))))
                    lab_path = list(
                        map(lambda x: os.path.join(data_root, 'FBMS', Annotations, seq.strip(), x), lab))
                    labels.extend(lab_path)

                    end_num = len(labels)
                    Index[seq.strip('\n')] = numpy.array([start_num, end_num])

                    for i in range(len(lab_path)):
                        img_path = lab_path[i].replace(Annotations, 'JPEGImages')
                        img_path = img_path.split('png')[0] + 'jpg'
                        video_list.append(img_path)


        self.video_list = video_list
        self.labels = labels
        self.Index = Index

        self.img_transform = Compose([
            py_vision.Resize((self.input_size, self.input_size)),
            py_vision.ToTensor(),
            py_vision.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
        self.gt_transform = Compose([
            py_vision.Resize((self.input_size, self.input_size)),
            py_vision.ToTensor()])

    def __len__(self):
        return len(self.video_list)

    def __getitem__(self, idx):
        img = self.video_list[idx]
        label = self.labels[idx]
        #label_name = self.video_list[idx].split('/')[-2] + '/' + self.video_list[idx].split('/')[-1]
        #label_name = label_name.replace('.jpg', '.png')
        seq_name = img.split("\\")[-2]
        image = cv2.imread(img)[:, :, ::-1].astype(numpy.uint8)
        label = cv2.imread(label, 0).astype(numpy.uint8)
        #shape = image.shape
        #shape = shape[:2]

        # --------------训练阶段-------------------
        if self.mode == 'train':
            my_index = self.Index[seq_name]
            search_index = [idx - 2, idx + 2]

            if search_index[0] < my_index[0]:
                search_index[0] = idx - 1
                if search_index[0] < my_index[0]:
                    search_index[0] = idx

            if search_index[1] > my_index[1]:
                search_index[1] = idx + 1
                if search_index[1] > my_index[1]:
                    search_index[1] = idx

            search_id = numpy.random.randint(search_index[0], search_index[1])

            if search_id == idx:
                search_id = numpy.random.randint(search_index[0], search_index[1])

            search_img = self.video_list[search_id]
            search_label = self.labels[search_id]
            search_img = cv2.imread(search_img)[:, :, ::-1].astype(numpy.uint8)
            search_label = cv2.imread(search_label, 0).astype(numpy.uint8)

            image, label = self.randomcrop(image, label, None)
            image, label = self.randomflip(image, label, None)

            search_img, search_label = self.randomcrop(search_img, search_label, None)
            search_img, search_label = self.randomflip(search_img, search_label, None)

            image = Image.fromarray(image)
            label = Image.fromarray(label)

            search_img = Image.fromarray(search_img)
            search_label = Image.fromarray(search_label)

            image = self.img_transform(image)
            label = self.gt_transform(label)
            search_img = self.img_transform(search_img)
            search_label = self.gt_transform(search_label)

            return image[0], label[0], search_img[0], search_label[0]


class GetImageDatasetGenerator:
    def __init__(self, img_path, input_size, mode):
        self.mode = mode

        self.input_size = input_size
        self.img_path = img_path
        self.randomcrop = RandomCrop()
        self.randomflip = RandomFlip()

        static_images = []
        static_labels = []

        with open(self.img_path + '/' + 'train.txt', 'r') as lines:  # 读取txt文件，里面都是图片的名字
            # a = isinstance(lines, Iterator) 这个代码应该挺有用的，判断这个对象是否是迭代器，不过需要import Iterator


            for line in lines:
                # strip() 方法用于移除字符串头尾指定的字符（默认为空格或换行符）或字符序列。static_images.append(line.strip())
                static_img_path = os.path.join(self.img_path + '/image-bp/' + line.strip() + '.jpg')
                static_images.append(static_img_path)
                static_label_path = os.path.join(self.img_path + '/mask-bp/' + line.strip() + '.png')
                static_labels.append(static_label_path)

        self.static_images = static_images
        self.static_labels = static_labels

        self.img_transform = Compose([
            py_vision.Resize((self.input_size, self.input_size)),
            py_vision.ToTensor(),
            py_vision.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
        self.gt_transform = Compose([
            py_vision.Resize((self.input_size, self.input_size)),
            py_vision.ToTensor()])

    def __len__(self):
        return len(self.static_images)

    def __getitem__(self, idx):

        static_img = self.static_images[idx]
        static_label = self.static_labels[idx]
        static_img = cv2.imread(static_img)[:, :, ::-1].astype(numpy.uint8)
        static_label = cv2.imread(static_label, 0).astype(numpy.uint8)

        # --------------训练阶段-------------------
        static_img, static_label = self.randomcrop(static_img, static_label, None)
        static_img, static_label = self.randomflip(static_img, static_label, None)

        static_img = Image.fromarray(static_img)
        static_label = Image.fromarray(static_label)

        static_img = self.img_transform(static_img)
        static_label = self.gt_transform(static_label)

        return static_img[0], static_label[0], static_img[0], static_label[0]