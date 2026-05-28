import os
import tarfile
import pickle
import numpy as np
import pandas as pd
import random

random.seed(2021)
from PIL import Image, ImageDraw, ImageFont
from scipy import io as scio
from math import radians, cos, sin, asin, sqrt, pi

"""
该代码用于生成一轮训练批次的图像和对应的属性信息,方便对比
"""


def find_images_and_targets_stanforddogs(root, dataset, istrain=False, aux_info=False):
    # 单个文件时打开
    # root = os.path.join(root, 'stanforddogs')
    if istrain:
        anno_data = scio.loadmat(os.path.join(root, 'train_list.mat'))
        image_info_id = 0
    else:
        anno_data = scio.loadmat(os.path.join(root, 'test_list.mat'))
        image_info_id = 12000
    images_and_targets = []
    images_info = []

    attrbitue_dict = {}
    index = 0  # Remove this line if not needed
    with open(os.path.join(root, 'output_attr_PAE_stanforddogs.txt'), 'r') as f:
        for line in f:
            image_id, attribute = line.strip().split(' ', 1)
            # 使用!!分割标识和属性
            addindexstr = str(index) + '!!' + attribute
            attrbitue_dict[image_id] = addindexstr
            index += 1

    for file, label in zip(anno_data['file_list'], anno_data['labels']):
        file_path = os.path.join(os.path.join(root, 'Images'), file[0][0])
        target = int(label[0]) - 1

        # 添加属性到images_info
        if aux_info:
            images_info.append({'attributes': attrbitue_dict[str(image_info_id)]})
            images_and_targets.append([file_path, target, attrbitue_dict[str(image_info_id)]])
            image_info_id += 1
        else:
            images_and_targets.append([file_path, target])

    return images_and_targets, None, images_info


def create_collage(images_and_targets, images_info, meta_indexes, output_path, rows, cols, thumbnail_size=(256, 256)):
    """
    根据给定的图像路径和属性信息创建图像拼贴画。
    
    :param images_and_targets: 图像路径和标签的列表。
    :param images_info: 图像的属性信息列表。
    :param meta_indexes: 要包含在拼贴画中的图像索引（空格分隔的字符串）。
    :param output_path: 保存拼贴画的输出路径。
    :param rows: 拼贴画中的行数。
    :param cols: 拼贴画中的列数。
    :param thumbnail_size: 每个图像缩略图的大小。
    """
    # 将字符串拆分为索引
    meta_index = meta_indexes.split(" ")
    selected_images = [(images_and_targets[int(idx)], images_info[int(idx)]) for idx in meta_index]

    # 计算拼图的大小和宽度
    collage_width = cols * thumbnail_size[0]
    collage_height = rows * (thumbnail_size[1] + 20)  # 给文本留出空间

    # 创建一个白色的背景图像
    collage_image = Image.new('RGB', (collage_width, collage_height), color='white')
    draw = ImageDraw.Draw(collage_image)
    # 加载字体
    font = ImageFont.load_default()

    for idx, ((image_path, target, _), image_info) in enumerate(selected_images):
        # 加载图像并调整大小
        image = Image.open(image_path).convert('RGB')
        image.thumbnail(thumbnail_size)

        # 计算图像位置
        x = (idx % cols) * thumbnail_size[0]
        y = (idx // cols) * (thumbnail_size[1] + 20)

        # 将图像粘贴到拼贴画上
        collage_image.paste(image, (x, y))

        # 绘制属性文本
        attribute = image_info['attributes']
        text_postion = (x, y + thumbnail_size[1] + 5)
        draw.text(text_postion, attribute, fill='black', font=font)

    # 保存拼贴画
    collage_image.save(output_path)


if __name__ == "__main__":
    root = r'E:/下载包/stanforddogs'
    dataset = 'stanforddogs'
    images_and_targets, _, images_info = find_images_and_targets_stanforddogs(root, dataset, istrain=True,
                                                                              aux_info=True)
    meta_index = "5696 2386 8026 7188 6951 4156 7392 10534 3830 11226 10471 6222 3981 356 705 3294 2241 9355 7695 4643 896 6611 4111 1721 7551 7130 6090 6294 8586 11145 4884 3392"

    # meta_index = "9489 3408 10526 926 10431 859 9960 7327 6668 2896 7782 8512 7774 11248 5138 4474 4397 11827 3504 8932 8002 10816 975 6266 9881 6749 8561 2900 7910 10305 1062 90"
    output_path = "collage_output.png"

    # 调整行数和列数，以适应你想展示的图像数量
    rows, cols = 4, 8
    create_collage(images_and_targets, images_info, meta_index, output_path, rows, cols)
