from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
import os
from tqdm import tqdm
import pandas as pd
from scipy import io as scio


"""
该代码用于各个数据集的PAE码,mplug存在bug内存会泄露,所以每次只能处理1w张图片
"""


def Get_PAE_CUB_200(root, min_index, max_index, istrain=False, aux_info=True):
    # 加载图像ID到类别标签的映射 (标签范围0-199)
    imageid2label = {}
    image_id_list = []
    with open(os.path.join(os.path.join(root, 'CUB_200_2011'), 'image_class_labels.txt'), 'r') as f:
        for line in f:
            image_id, label = line.split()
            imageid2label[int(image_id)] = int(label) - 1
    # 加载图像ID到训练/测试划分的映射
    imageid2split = {}
    with open(os.path.join(os.path.join(root, 'CUB_200_2011'), 'train_test_split.txt'), 'r') as f:
        for line in f:
            image_id, split = line.split()
            imageid2split[int(image_id)] = int(split)
            image_id_list.append(image_id)
    images_and_targets = []
    images_info = []
    attributes_name_list = []
    images_root = os.path.join(os.path.join(root, 'CUB_200_2011'), 'images')
    attributes_root = os.path.join(os.path.join(root, 'CUB_200_2011'), 'attributes')
    imageid2attribute = {}
    attributes_txt = os.path.join(os.path.join(root, 'CUB_200_2011'), 'attributes.txt')

    # 加载属性名称列表
    with open(attributes_txt, 'r') as f:
        for line in f:
            attribute_id, attribute_name = line.strip().split(' ')
            attributes_name_list.append(attribute_name)  # 存储所有312个属性名称
    # 构建图像ID到属性向量的映射
    with open(os.path.join(attributes_root, 'image_attribute_labels.txt'), 'r') as f:
        for line in f:
            if len(line.split()) == 6:
                image_id, attribute_id, is_present, _, _, _ = line.split()
            else:
                image_id, attribute_id, is_present, certainty_id, time = line.split()
            if int(image_id) not in imageid2attribute:
                imageid2attribute[int(image_id)] = [0 for i in range(312)]
            imageid2attribute[int(image_id)][int(attribute_id) - 1] = int(is_present)

    save_path = r'E:\bird detection\code\MetaFormer_CLIP-long-clip\tools\output_sentence_PAE_CUB.txt'
    if min_index == 0 and os.path.exists(save_path):
        os.remove(save_path)
    with open(save_path, 'a') as outputfile:
        with open(os.path.join(os.path.join(root, 'CUB_200_2011'), 'images.txt'), 'r') as f:
            for index, line in tqdm(enumerate(f)):
                # 批量写入PAE# 只处理指定索引范围内的图像
                if index >= min_index and index < max_index:
                    image_id, file_name = line.split()
                    print(image_id, file_name)
                    file_name = file_name.replace('/', '\\')
                    file_path = os.path.join(images_root, file_name)
                    print(file_path)

                    input_vqa = {
                        'image': '{}'.format(file_path),
                        'question': 'Use a word to describe.What is the background environment of birds?',
                        # 'question': 'Use a word to describe.What is the action of the bird in the picture?',
                    }
                    Background_PAE = pipeline_vqa(input_vqa).get('text')

                    input_vqa = {
                        'image': '{}'.format(file_path),
                        #'question': 'Use a word to describe.What is the background environment of birds?',
                        'question': 'Use a word to describe.What is the action of the bird in the picture?',
                    }
                    Action_PAE = pipeline_vqa(input_vqa).get('text')

                    # 转换属性
                    attributes = imageid2attribute[int(image_id)]
                    attributes_transformed = [attributes_name_list[i] for i, val in enumerate(attributes) if val == 1]
                    attributes_transformed.insert(0, Action_PAE)
                    attributes_transformed.insert(0, Background_PAE)

                    # # 使用图像描述模型生成视觉描述
                    # prompt_PAE = pipeline_caption(file_path).get('caption')

                    # # 转换属性
                    # attributes = imageid2attribute[int(image_id)]
                    # attributes_transformed = [attributes_name_list[i] for i, val in enumerate(attributes) if val == 1]
                    # attributes_transformed.insert(0, prompt_PAE)

                    # 将结果写入文件
                    result = f"{image_id} {','.join(attributes_transformed)}"
                    outputfile.write(result + '\n')
    outputfile.close()
    print("CUB_PAE {} to {}is done! location is :{}".format(min_index, max_index, save_path))
    # return images_and_targets, None, images_info, image_id_list


def Get_PAE_Nabirds(root, min_index, max_index, istrain=False, aux_info=True):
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

    images_and_targets = []
    images_info = []

    # 判断文件存不存在
    save_path = './tools/output_attr_PAE_Nabirds.txt'
    if min_index == 0 and os.path.exists(save_path):
        os.remove(save_path)
    with open(save_path, 'a') as outputfile:
        for index, row in tqdm(data.iterrows()):
            if index >= min_index and index < max_index:
                file_path = os.path.join(os.path.join(root, 'images'), row['filepath'])
                target = int(label_map[row['target']])
                # images_and_targets.append([file_path, target])
                attributes_transformed = []

                # 得到PAE码
                input_vqa = {
                    'image': '{}'.format(file_path),
                    'question': 'Use a word to describe.What is the background environment of birds?',
                    # 'question': 'Use a word to describe.What is the action of the bird in the picture?',
                }
                Background_PAE = pipeline_vqa(input_vqa).get('text')

                input_vqa = {
                    'image': '{}'.format(file_path),
                    # 'question': 'Use a word to describe.What is the background environment of birds?',
                    'question': 'Use a word to describe.What is the action of the bird in the picture?',
                }
                Action_PAE = pipeline_vqa(input_vqa).get('text')

                attributes_transformed.insert(0, Action_PAE)
                attributes_transformed.insert(0, Background_PAE)

                # 写入文件
                result = f"{row['img_id']} {','.join(attributes_transformed)}"
                outputfile.write(result + '\n')
    outputfile.close()
    print("Nabirds_PAE {} to {}is done! location is :{}".format(min_index, max_index, save_path))

    # return images_and_targets, None, images_info


# 12,000 张用于训练，8,580 张用于测试
def GET_PAE_stanforddogs(root, min_index, max_index, istrain=False, aux_info=True):
    images_and_targets = []
    images_info = []

    train_anno_data = scio.loadmat(os.path.join(root,
                                                'stanforddogs\\train_list.mat'))
    test_anno_data = scio.loadmat(os.path.join(root,
                                               'stanforddogs\\test_list.mat'))
    # 将训练集数据添加到列表中
    for file, label in zip(train_anno_data['file_list'], train_anno_data['labels']):
        file_path = os.path.join(os.path.join(root,
                                              'stanforddogs\\Images'), file[0][0])
        target = int(label[0]) - 1
        images_and_targets.append([file_path, target])

    # 将测试集数据添加到列表中
    for file, label in zip(test_anno_data['file_list'], test_anno_data['labels']):
        file_path = os.path.join(os.path.join(root,
                                              'stanforddogs\\Images'), file[0][0])
        target = int(label[0]) - 1
        images_and_targets.append([file_path, target])

    # 判断文件存不存在
    save_path = r'E:\bird detection\code\MetaFormer_CLIP-long-clip\tools\output_attr_PAE_stanforddogs.txt'
    if min_index == 0 and os.path.exists(save_path):
        os.remove(save_path)
    with open(save_path, 'a') as outputfile:
        for index, file_path_label in tqdm(enumerate(images_and_targets)):
            file_path, target = file_path_label[0], file_path_label[1]
            if index >= min_index and index < max_index:
                # images_and_targets.append([file_path, target])
                attributes_transformed = []

                # 得到PAE码
                input_vqa = {
                    'image': '{}'.format(file_path),
                    'question': 'Use a word to describe.What is the background environment of dog?',
                    # 'question': 'Use a word to describe.What is the action of the bird in the picture?',
                }
                Background_PAE = pipeline_vqa(input_vqa).get('text')

                input_vqa = {
                    'image': '{}'.format(file_path),
                    # 'question': 'Use a word to describe.What is the background environment of birds?',
                    'question': 'Use a word to describe.What is the action of the dog in the picture?',
                }
                Action_PAE = pipeline_vqa(input_vqa).get('text')

                attributes_transformed.insert(0, Action_PAE)
                attributes_transformed.insert(0, Background_PAE)

                # 写入文件
                result = f"{index} {','.join(attributes_transformed)}"
                outputfile.write(result + '\n')
        outputfile.close()
    print("standford_PAE {} to {}is done! location is :{}".format(min_index, max_index, save_path))


def GET_PAE_birdsnap(root, min_index, max_index):
    root = os.path.join(root, 'birdsnap')
    train_images_and_targets = []
    images_and_targets = []
    images_info = []
    test_images_full = []
    test_images_and_targets = []
    train_info = []
    test_info = []
    attrbitue_dict = {}
    # 打开测试数据集
    with open(os.path.join(root, 'test_images.txt'), 'r') as f:
        for line in f:
            test_images_full.append(os.path.join(root, 'images', line.strip()))

    # #打开PAE文件
    # with open(os.path.join(root, 'output_attr_PAE_birdsnap.txt'), 'r') as f:
    #     for line in f:
    #         image_id, attribute = line.strip().split(' ',1)
    #         #使用!!分割标识和属性
    #         addindexstr = str(index) + '!!'+ attribute
    #         attrbitue_dict[image_id] = addindexstr
    #         index += 1

    with open(os.path.join(root, 'images.txt'), 'r') as f:
        for line in f:
            _, _, file_path, target, *rest = line.split()
            file_path = os.path.join(root, 'images', file_path)
            images_and_targets.append([file_path, target])

    # 判断文件存不存在
    save_path = './tools/output_attr_PAE_stanforddogs.txt'
    if min_index == 0 and os.path.exists(save_path):
        os.remove(save_path)
    with open(save_path, 'a') as outputfile:
        for index, file_path_label in tqdm(enumerate(images_and_targets)):
            file_path, target = file_path_label[0], file_path_label[1]
            if index >= min_index and index < max_index:
                # images_and_targets.append([file_path, target])
                attributes_transformed = []

                # 得到PAE码
                input_vqa = {
                    'image': '{}'.format(file_path),
                    'question': 'Use a word to describe.What is the background environment of bird?',
                    # 'question': 'Use a word to describe.What is the action of the bird in the picture?',
                }
                Background_PAE = pipeline_vqa(input_vqa).get('text')

                input_vqa = {
                    'image': '{}'.format(file_path),
                    # 'question': 'Use a word to describe.What is the background environment of birds?',
                    'question': 'Use a word to describe.What is the action of the bird in the picture?',
                }
                Action_PAE = pipeline_vqa(input_vqa).get('text')

                attributes_transformed.insert(0, Action_PAE)
                attributes_transformed.insert(0, Background_PAE)

                # 写入文件
                result = f"{index} {','.join(attributes_transformed)}"
                outputfile.write(result + '\n')
        outputfile.close()
    print("birdsnap_PAE {} to {}is done! location is :{}".format(min_index, max_index, save_path))

    return images_and_targets, None, images_info


def Get_PAE_oxfordpet(root, min_index, max_index):
    root = os.path.join(root, 'oxfordpet')
    images_and_targets = []
    images_info = []
    attrbitue_dict = {}

    # 判断文件存不存在
    save_path = './tools/output_attr_PAE_oxfordpet.txt'
    if min_index == 0 and os.path.exists(save_path):
        os.remove(save_path)
    index = 0
    with open(os.path.join(root, 'trainval.txt'), 'r') as f:
        for line in f:
            image_path, target, *rest = line.split()
            file_path = os.path.join(root, 'images', image_path + '.jpg')
            target = int(target) - 1
            images_and_targets.append([file_path, target])

    print(index)

    with open(os.path.join(root, 'test.txt'), 'r') as f:
        for line in f:
            image_path, target, *rest = line.split()
            file_path = os.path.join(root, 'images', image_path + '.jpg')
            target = int(target) - 1
            images_and_targets.append([file_path, target])

    with open(save_path, 'a') as outputfile:
        for index, file_path_label in tqdm(enumerate(images_and_targets)):
            file_path, target = file_path_label[0], file_path_label[1]
            if index >= min_index and index < max_index:
                # images_and_targets.append([file_path, target])
                attributes_transformed = []

                # 得到PAE码
                input_vqa = {
                    'image': '{}'.format(file_path),
                    'question': 'Use a word to describe.What is the background environment of the picture?',
                    # 'question': 'Use a word to describe.What is the action of the bird in the picture?',
                }
                Background_PAE = pipeline_vqa(input_vqa).get('text')

                input_vqa = {
                    'image': '{}'.format(file_path),
                    # 'question': 'Use a word to describe.What is the background environment of birds?',
                    'question': 'Use a word to describe.What is the action of the dog or cat in the picture?',
                }
                Action_PAE = pipeline_vqa(input_vqa).get('text')

                attributes_transformed.insert(0, Action_PAE)
                attributes_transformed.insert(0, Background_PAE)

                # 写入文件
                result = f"{index} {','.join(attributes_transformed)}"
                outputfile.write(result + '\n')
        outputfile.close()
    print("oxford_PAE {} to {}is done! location is :{}".format(min_index, max_index, save_path))


if __name__ == "__main__":
    root = 'E:\\bird detection\\code\\MetaFormer_CLIP-long-clip\\datasets'
    dataset = 'stanforddogs'
    # 加载mPlug模型
    model_id = 'damo/mplug_visual-question-answering_coco_large_en'
    pipeline_vqa = pipeline(Tasks.visual_question_answering, model=model_id)
    # pipeline_vqa = pipeline(Tasks.visual_question_answering, model=model_id)

    # # model_id = '-'  # 图像描述模型
    # model_id = 'damo/mplug_visual-question-answering_coco_large_en'
    # pipeline_caption = pipeline(Tasks.image_captioning, model=model_id, device='cuda')

    # model_id = 'damo/mplug_visual-question-answering_coco_large_en'
    # pipeline_caption = pipeline(Tasks.visual_question_answering, model=model_id, device='cuda')

    # 每次以1w为单位增加,具体看内存大小
    min_index = 0
    max_index = 10000

    if dataset == 'cub-200':
        Get_PAE_CUB_200(root, min_index, max_index)
    elif dataset == 'nabirds':
        Get_PAE_Nabirds(root, min_index, max_index)
    elif dataset == 'stanforddogs':
        GET_PAE_stanforddogs(root, min_index, max_index)
    elif dataset == 'birdsnap':
        GET_PAE_birdsnap(root, min_index, max_index)
    elif dataset == 'oxfordpet':
        Get_PAE_oxfordpet(root, min_index, max_index)
