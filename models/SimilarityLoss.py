import torch
import torch.nn.functional as F
import clip
import numpy as np
import torch.nn as nn
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy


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
        # print('=========using KL Loss=and has temperature and * bz==========')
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
    gt = np.zeros(shape=(num, num))
    for i, label in enumerate(labels):
        for k in range(num):
            if torch.allclose(labels[k], label, atol=1e-05):
                gt[i, k] = 1
    return gt


# def min_max_scaling(tensor):
#     min_val = tensor.min(dim=1, keepdim=True)[0]
#     max_val = tensor.max(dim=1, keepdim=True)[0]
#     scaled_tensor = (tensor - min_val) / (max_val - min_val)
#     return scaled_tensor

def min_max_scaling(tensor):
    min_val = tensor.min(dim=1, keepdim=True)[0]
    max_val = tensor.max(dim=1, keepdim=True)[0]
    scaled_tensor = (tensor - min_val) / (max_val - min_val)
    return scaled_tensor


def create_logits(image_embedding, text_embedding, logit_scale):
    image_embedding /= image_embedding.norm(dim=-1, keepdim=True)
    text_embedding /= text_embedding.norm(dim=-1, keepdim=True)

    logits_per_image = logit_scale * image_embedding.float()
    logits_per_text = logit_scale * text_embedding.float()

    return logits_per_image, logits_per_text


# 将图像特征转换成二维数组
def get_loss(image_features, text_features, target):
    # 假设 list_id 是标签数据
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # 假设 logit_scale 是缩放因子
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
    return total_loss, simrect_np


if __name__ == "__main__":
    clip_model, preprocess = clip.load("ViT-B/32")
    meta = ['eatting,water', 'standing,water', 'standing,water', 'standing,water', 'standing,water', 'standing,water']
    metatoken = clip.tokenize(meta).cuda()
    # print(metatoken)
    target = torch.tensor([51, 77, 12, 34, 0, 30], device='cuda:0')
    text_features = clip_model.encode_text(metatoken).float()
    print(text_features.size())
    image_features = torch.randn([6, 512]).cuda()
    loss, _ = get_loss(image_features, text_features, target)
    print(loss.item())
