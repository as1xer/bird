import torch
import torchvision
import torchvision.transforms as T
import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image, ImageDraw, ImageFont
from scipy import io as scio
from tqdm import tqdm
import pandas as pd




def find_images_and_targets_stanforddogs(root, dataset, istrain=False, aux_info=False):
    #单个文件时打开
    # root = os.path.join(root, 'stanforddogs')
    file_paths = []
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
            image_id, attribute = line.strip().split(' ',1)
            #使用!!分割标识和属性
            addindexstr = str(index) + '!!'+ attribute
            attrbitue_dict[image_id] = addindexstr
            index += 1

    for file, label in zip(anno_data['file_list'], anno_data['labels']):
        file_path = os.path.join(os.path.join(root, 'Images'), file[0][0])
        target = int(label[0]) - 1
        
        #添加属性到images_info
        if aux_info:
            images_info.append({'attributes':attrbitue_dict[str(image_info_id)]})
            images_and_targets.append([file_path, target,attrbitue_dict[str(image_info_id)]])
            image_info_id += 1     
        else:
             
            file_paths.append(file_path)

    return file_paths, None, images_info

def find_images_and_targets_cub200(root, dataset, istrain=False, aux_info=False):
    imageid2label = {}
    with open(os.path.join(os.path.join(root, 'CUB_200_2011'), 'image_class_labels.txt'), 'r') as f:
        for line in f:
            image_id, label = line.split()
            imageid2label[int(image_id)] = int(label) - 1
    imageid2split = {}
    with open(os.path.join(os.path.join(root, 'CUB_200_2011'), 'train_test_split.txt'), 'r') as f:
        for line in f:
            image_id, split = line.split()
            imageid2split[int(image_id)] = int(split)
    images_and_targets = []
    images_info = []
    images_root = os.path.join(os.path.join(root, 'CUB_200_2011'), 'images')
    # bert_embedding_root = os.path.join(root,'bert_embedding_cub')
    # text_root = os.path.join(root,'text_c10')
    with open(os.path.join(os.path.join(root, 'CUB_200_2011'), 'images.txt'), 'r') as f:
        for line in f:
            image_id, file_name = line.split()
            file_path = os.path.join(images_root, file_name)
            target = imageid2label[int(image_id)]
            # if aux_info:
            #     # with open(os.path.join(bert_embedding_root,file_name.replace('.jpg','.pickle')),'rb') as f_bert:
            #     #     bert_embedding = pickle.load(f_bert)
            #     #     bert_embedding = bert_embedding['embedding_words']
            #     text_list = []
            #     with open(os.path.join(text_root,file_name.replace('.jpg','.txt')),'r') as f_text:
            #         for line in f_text:
            #             line = line.encode(encoding='UTF-8',errors='strict')
            #             line = line.replace(b'\xef\xbf\xbd\xef\xbf\xbd',b' ')
            #             line = line.decode('UTF-8','strict')
            #             text_list.append(line)
            if istrain and imageid2split[int(image_id)] == 1:
                if aux_info:
                    pass
                    # images_and_targets.append([file_path,target,bert_embedding])
                    # images_info.append({'text_list':text_list})
                else:
                    images_and_targets.append(file_path)
            elif not istrain and imageid2split[int(image_id)] == 0:
                if aux_info:
                    pass
                    # images_and_targets.append([file_path,target,bert_embedding])
                    # images_info.append({'text_list':text_list})
                else:
                    images_and_targets.append(file_path)
    return images_and_targets, None, images_info

def find_images_and_targets_nabirds(root, dataset, istrain=False, aux_info=True):
    root = os.path.join(root, 'nabirds')
    image_paths = pd.read_csv(os.path.join(root, 'images.txt'), sep=' ', names=['img_id', 'filepath'])
    image_class_labels = pd.read_csv(os.path.join(root, 'image_class_labels.txt'), sep=' ', names=['img_id', 'target'])
    label_list = list(set(image_class_labels['target']))
    label_list = sorted(label_list)
    label_map = {k: i for i, k in enumerate(label_list)}
    train_test_split = pd.read_csv(os.path.join(root, 'train_test_split.txt'), sep=' ',
                                   names=['img_id', 'is_training_img'])
    data = image_paths.merge(image_class_labels, on='img_id')
    data = data.merge(train_test_split, on='img_id')
    if istrain:
        data = data[data.is_training_img == 1]
    else:
        data = data[data.is_training_img == 0]
    images_and_targets = []
    images_info = []

    attrbitue_dict = {}
    #增加标识方便读取
    index = 0
    with open(os.path.join(root, 'output_attr_PAE_Nabirds.txt'), 'r') as f:
        for line in f:
            image_id, attribute = line.strip().split(' ',1)
            #使用!!分割标识和属性
            addindexstr = str(index) + '!!'+ attribute
            attrbitue_dict[image_id] = addindexstr
            index += 1

    for index, row in data.iterrows():
        file_path = os.path.join(os.path.join(root, 'images'), row['filepath'])
        target = int(label_map[row['target']])

        if aux_info:
            image_id = str(row['img_id'])
            attributes = attrbitue_dict[image_id]
            images_and_targets.append([file_path, target,attributes])
            images_info.append({'attributes': attributes})
        else:
            images_and_targets.append(file_path)

    return images_and_targets, None, images_info

def find_images_and_targets_oxfordpet(root, dataset, istrain=False, aux_info=False):
    root = os.path.join(root,'oxfordpet')
    images_and_targets = []
    images_info = []
    attrbitue_dict = {}
    #增加标识方便读取
    
    index = 0
    if istrain:
        with open(os.path.join(root,'trainval.txt'),'r') as f:
            for line in f:
                image_path,target,*rest = line.split()
                file_path = os.path.join(root,'images',image_path+'.jpg')
                target = int(target)-1
                images_and_targets.append(file_path)

    else:
        index = 3680
        with open(os.path.join(root,'test.txt'),'r') as f:
            for line in f:
                image_path,target,*rest = line.split()
                file_path = os.path.join(root,'images',image_path+'.jpg')
                target = int(target)-1
                images_and_targets.append(file_path)

    return images_and_targets, None, images_info


if __name__ == '__main__':
    # 使用 DeepLabv3+ 预训练模型
    model = torchvision.models.segmentation.deeplabv3_resnet101(pretrained=True)
    model.eval()  # 设置模型为评估模式

    # 定义图像预处理函数
    preprocess = T.Compose([
        T.Resize((256,256)),
        T.Lambda(lambda x: x.convert('RGB')),  # 将图像转换为三通道
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    #狗是 12,背景是 0,猫是8，鸟是3

    category_id = 0
    batch_size = 32
    # 加载图像
    # file_paths,_,_= find_images_and_targets_stanforddogs('./datasets', 'stanforddogs', istrain=True, aux_info=False)
    file_paths,_,_= find_images_and_targets_cub200('./datasets/cub-200', 'stanforddogs', istrain=False, aux_info=False)
    # file_paths,_,_= find_images_and_targets_nabirds('./datasets', 'stanforddogs', istrain=False, aux_info=False)
    # file_paths,_,_= find_images_and_targets_oxfordpet('./datasets', 'stanforddogs', istrain=False, aux_info=False)

    ratios = []
    for batch_start in tqdm(range(0, len(file_paths), batch_size)):
        batch_end = min(batch_start + batch_size, len(file_paths))
        batch_images = file_paths[batch_start:batch_end]

        input_tensors = []
        for file_path in batch_images:
            img = Image.open(file_path)
            input_tensors.append(preprocess(img))

        input_batch = torch.stack(input_tensors)

        # 检查 GPU 可用性
        if torch.cuda.is_available():
            input_batch = input_batch.to('cuda')
            model.to('cuda')

        # 执行前向传播
        with torch.no_grad():
            outputs = model(input_batch)['out']

        # 计算每张图像中狗这一类别的像素占比
        for output in outputs:
            output_predictions = output.argmax(0).cpu().numpy()
            img_pixels = np.count_nonzero(output_predictions == category_id)
            total_pixels = output_predictions.size
            ratio = img_pixels / total_pixels
            ratios.append(ratio)

    # 计算平均占比
    # average_ratio = np.mean(ratios)
    # 计算平均占比，但排除掉占比为0的个体
    ratios_non_zero = [ratio for ratio in ratios if ratio > 0.05]
    average_ratio_non_zero = np.mean(ratios_non_zero) if ratios_non_zero else 0

    # 输出结果
    for i, ratio in enumerate(ratios):
        print(f"图像 {i+1} 中{category_id}类别像素占比: {ratio:.2%}")
    print(f"所有图像中{category_id}类别像素平均占比: {average_ratio_non_zero:.2%}")

    # 可视化分割结果（可以选择一张图像展示）
    plt.imshow(outputs[0].argmax(0).cpu(), cmap='gray')
    plt.title(f"Dog Category Pixel Ratio: {ratios[0]:.2%}")
    plt.show()