import os
import torch
import clip
from tqdm import tqdm



def convert_attributes_to_clip_prompts(input_file, output_file, template="A photo of a bird with {}"):
    """
    将CUB-200属性文件转换为CLIP模型可用的文本提示

    参数:
    input_file: 输入的属性文件路径
    output_file: 输出的CLIP文本提示文件路径
    template: 用于生成提示的模板字符串
    """
    # 打开输入和输出文件
    with open(input_file, 'r') as f_in, open(output_file, 'w') as f_out:
        # 处理每一行
        for line in tqdm(f_in, desc="Processing lines"):
            parts = line.strip().split()
            if len(parts) < 2:  # 至少需要图像ID和一个属性
                continue

            image_id = parts[0]
            attributes = parts[1].split(',')  # 分割属性列表

            # 提取背景和动作描述
            background = attributes[0] if len(attributes) > 0 else "unknown background"
            action = attributes[1] if len(attributes) > 1 else "unknown action"

            # 提取并处理剩余的属性
            feature_attributes = attributes[2:] if len(attributes) > 2 else []

            # 将属性列表转换为自然语言描述
            feature_descriptions = []
            for attr in feature_attributes:
                # 处理属性名称，例如 "has_bill_shape::hooked" 转换为 "a hooked bill"
                if '::' in attr:
                    parts = attr.split('::')
                    if len(parts) == 2:
                        category, value = parts
                        # 移除前缀 "has_"
                        if category.startswith("has_"):
                            category = category[4:]
                        # 转换为更自然的描述
                        description = f"{value} {category}"
                        feature_descriptions.append(description)

            # 组合所有描述
            if feature_descriptions:
                features_text = ", ".join(feature_descriptions)
                # 构建完整的提示
                prompt = template.format(f"{action} in {background}, {features_text}")
            else:
                prompt = template.format(f"{action} in {background}")

            # 写入输出文件（格式：图像ID | 提示文本）
            f_out.write(f"{image_id} | {prompt}\n")

    print(f"转换完成！提示已保存到 {output_file}")


# 示例使用
# input_file = "ouput_attr_PAEandALL.txt"  # 您生成的属性文件
# output_file = "clip_prompts_CUB.txt"  # 输出的CLIP提示文件
#
# convert_attributes_to_clip_prompts(input_file, output_file)


# 可选：加载CLIP模型并将文本提示转换为特征
def encode_prompts_to_features(prompt_file, output_features_file):
    """将文本提示编码为CLIP特征向量"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load("ViT-B/32", device=device)

    prompts = []
    image_ids = []

    with open(prompt_file, 'r') as f:
        for line in f:
            parts = line.strip().split(' | ')
            if len(parts) == 2:
                image_ids.append(parts[0])
                prompts.append(parts[1])

    # 批量编码文本提示
    all_features = []
    batch_size = 32

    for i in tqdm(range(0, len(prompts), batch_size), desc="Encoding prompts"):
        batch = prompts[i:i + batch_size]
        text_tokens = clip.tokenize(batch).to(device)

        with torch.no_grad():
            text_features = model.encode_text(text_tokens)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            all_features.append(text_features.cpu())

    # 合并所有批次的特征
    all_features = torch.cat(all_features, dim=0)

    # 保存特征（图像ID -> 特征向量的映射）
    features_dict = {image_id: features for image_id, features in zip(image_ids, all_features)}
    torch.save(features_dict, output_features_file)

    print(f"特征已保存到 {output_features_file}")

# 示例使用
# encode_prompts_to_features("clip_prompts_CUB.txt", "clip_features_CUB.pt")

# def encode_prompts_to_features(prompt_file, output_features_file, model_name="apple/longclip-vit-b-32"):
#     """将文本提示编码为LongCLIP特征向量"""
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#
#     # 加载LongCLIP模型和处理器
#     model = LongCLIPModel.from_pretrained(model_name).to(device)
#     processor = LongCLIPProcessor.from_pretrained(model_name)
#
#     prompts = []
#     image_ids = []
#
#     with open(prompt_file, 'r') as f:
#         for line in f:
#             parts = line.strip().split(' | ')
#             if len(parts) == 2:
#                 image_ids.append(parts[0])
#                 prompts.append(parts[1])
#
#     # 批量编码文本提示
#     all_features = []
#     batch_size = 8  # LongCLIP通常需要更小的批次大小
#
#     for i in tqdm(range(0, len(prompts), batch_size), desc="Encoding prompts"):
#         batch = prompts[i:i + batch_size]
#
#         # 使用LongCLIP处理器处理文本
#         text_inputs = processor(
#             text=batch,
#             return_tensors="pt",
#             padding=True,
#             truncation=True,
#             max_length=512  # 可根据模型配置调整
#         ).to(device)
#
#         with torch.no_grad():
#             # 使用LongCLIP编码文本
#             text_outputs = model.get_text_features(**text_inputs)
#
#             # 归一化特征
#             text_features = text_outputs / text_outputs.norm(dim=-1, keepdim=True)
#             all_features.append(text_features.cpu())
#
#     # 合并所有批次的特征
#     all_features = torch.cat(all_features, dim=0)
#
#     # 保存特征（图像ID -> 特征向量的映射）
#     features_dict = {image_id: features for image_id, features in zip(image_ids, all_features)}
#     torch.save(features_dict, output_features_file)
#
#     print(f"特征已保存到 {output_features_file}")


if __name__ == "__main__":
    input_file = r"E:\bird detection\code\MetaFormer_CLIP-long-clip\tools\output_sentence_PAE_CUB.txt"  # 您生成的属性文件
    output_file = r"E:\bird detection\code\clip_prompts_CUB.txt"  # 输出的CLIP提示文件

    # convert_attributes_to_clip_prompts(input_file, output_file)
    encode_prompts_to_features(output_file, r"E:\bird detection\code\clip_features_CUB.pt")