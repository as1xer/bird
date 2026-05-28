import torch
import torch.nn.functional as F
import numpy as np
import torch.nn as nn
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
from PIL import Image
from matplotlib.colors import ListedColormap
# 获取当前脚本的路径
current_path = os.path.dirname(os.path.abspath(__file__))

# 获取上一层目录的路径
parent_path = os.path.dirname(current_path)

# 将上一层目录添加到sys.path
sys.path.append(parent_path)
# from LongCLIP import longclip
from clip import clip

# 假设你有图像特征和文本特征
# image_features 是形状为 (1,512) 的图像特征张量
# text_features 是形状为 (1, 512) 的文本特征张量
class KLLoss(nn.Module):
    """Loss that uses a 'hinge' on the lower bound.
    This means that for samples with a label value smaller than the threshold, the loss is zero if the prediction is
    also smaller than that threshold.
    args:
        error_matric:  What base loss to use (MSE by default).
        threshold:  Threshold to use for the hinge.
        clip:  Clip the loss if it is above this value.
    """

    def __init__(self, error_metric=nn.KLDivLoss(size_average=True, reduce=True)):
        super().__init__()
        #print('=========using KL Loss=and has temperature and * bz==========')
        self.error_metric = error_metric

    def forward(self, prediction, label):
        batch_size = prediction.shape[0]
        probs1 = F.log_softmax(prediction, 1)
        probs2 = F.softmax(label * 10, 1)
        # 将 probs1 的第二个维度变为 batch_size
        probs1 = probs1.view(-1, probs1.shape[-1])
        loss = self.error_metric(probs1, probs2) * batch_size
        return loss

def gen_label(labels):
    num = len(labels)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gt = np.zeros(shape=(num,num))
    for i, label in enumerate(labels):
        for k in range(num):
            if torch.allclose(labels[k], label, atol=1e-05):
                gt[i,k] = 1
    return gt

def min_max_scaling(tensor):
    min_val = tensor.min(dim=1, keepdim=True)[0]
    max_val = tensor.max(dim=1, keepdim=True)[0]
    scaled_tensor = (tensor - min_val) / (max_val - min_val)
    return scaled_tensor

def create_logits(image_embedding, text_embedding, logit_scale):
    image_embedding /= image_embedding.norm(dim=-1, keepdim=True)
    text_embedding /= text_embedding.norm(dim=-1, keepdim=True)
    
    logits_per_image = logit_scale * image_embedding.float()
    logits_per_text =  logit_scale * text_embedding.float()
    
    return logits_per_image, logits_per_text

# 将图像特征转换成二维数组
def get_loss(image_features,text_features,target):
    # 假设 list_id 是标签数据
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # # 假设 logit_scale 是缩放因子
    logit_scale = torch.tensor(3.17)  # 假设缩放因子为 0.5

    # # 计算logits
    logits_per_image, logits_per_text = create_logits(image_features, text_features, logit_scale)
    # #计算相似度矩阵并传出
    if 1:
        simrect = torch.mm(logits_per_image, logits_per_text.T)

        ground_truth = torch.tensor(gen_label(target), dtype=torch.float32, device=device)
        # 计算损失
        loss = KLLoss()
        # 计算总损失
        total_loss = loss(simrect, ground_truth)
        simrect_np = simrect.cpu().detach().numpy()
    else:
        cosine_sim = F.cosine_similarity(logits_per_image.unsqueeze(1), logits_per_text.unsqueeze(0), dim=2)
        ground_truth = torch.tensor(gen_label(target), dtype=torch.float32, device=device)
        # 计算损失
        loss = torch.nn.MSELoss()
        # 计算总损失
        total_loss = loss(cosine_sim, ground_truth)
        simrect_np = cosine_sim.cpu().detach().numpy()
    return total_loss,simrect_np


if __name__ == "__main__":
    # 设置随机种子以确保每次运行结果相同（仅用于调试）
    torch.manual_seed(1234)
    #clip_model, preprocess = longclip.load("./LongCLIP/longclip-B.pt", device='cuda')
    clip_model, preprocess = clip.load("ViT-B/32")
    text_features = []
    #meta = ['walking,park', 'sleeping,forest', 'playing,beach', 'running,office', 'flying,desert', 'sitting,glass', 'jumping,street', 'standing,water', 'eating,house', 'swimming,mountain', 'walking,forest', 'playing,glass', 'eating,desert', 'flying,beach', 'sleeping,park']

    # meta = ["a page of text about segmentation",
    #         "a portrait of an astronaut with the American flag",
    #         "a rocket standing on a launchpad",
    #         "a facial photo of a tabby cat",
    #         "a black-and-white silhouette of a horse", 
    #         "a cup of coffee on a saucer",
    #         "a person looking at a camera on a tripod",
    #          "a red motorcycle standing in a garage"]

    meta = ["woods,sitting",
            "forest,standing",
            "rocky,standing",
            "wetlands,swimming",
            "blurry,standing",
            "forest,sitting",
            "grassland,standing",
            "grassland,standing"]

    for meta in meta:
        metatoken = clip.tokenize(meta).cuda()
        text_sequence, text_feature = clip_model.encode_text(metatoken)
        text_features.append(text_feature)

    target  = torch.tensor([0,1,2,3,4,5,6,7],device='cuda:0')
    text_features = torch.cat(text_features, dim=0)
    text_features = text_features.float()

    #处理图像
    #image_features = torch.randn([8, 512]).cuda()
    images = []
    image_path = [f"./tools/test/test_images/nabirds/{i}.jpg" for i in range(8)]
    for filename in image_path:
        image = Image.open(filename).convert('RGB')
        images.append(preprocess(image))
    image_input = torch.tensor(np.stack(images)).cuda()
    image_features = clip_model.encode_image(image_input).float()
    print(image_features.shape,text_features.shape)
    total_loss,simrect_np = get_loss(image_features, text_features,target)
    print(total_loss)
   
    # 计算每行的最大值位置
    max_indices = np.argmax(simrect_np, axis=1)
    # 创建自定义的颜色映射
    cmap = sns.color_palette("viridis", as_cmap=True)
    cmap_max = ListedColormap(['yellow'])
            
    plt.figure(figsize=(10,10))
    #sns.heatmap(simrect_np,annot=True,fmt='.3f',cmap='viridis',mask=mask)
    # 显示原始热力图
    sns.heatmap(simrect_np, annot=True, fmt='.2f', cmap=cmap)
    # 覆盖每行的最大值
    for i in range(len(max_indices)):
        plt.gca().add_patch(plt.Rectangle((max_indices[i], i), 1, 1, fill=False, edgecolor='yellow', lw=3))

    plt.title("Similarity Matrix")
    plt.xlabel("Text Features")
    plt.ylabel("Image Features")
    plt.savefig(f"./tools/test/epoch_simrect.png")
    plt.close()
