import os
import torch
import clip
from tqdm import tqdm
from LongCLIP import longclip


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
            f_out.write(f"{image_id} {prompt}\n")

    print(f"转换完成！提示已保存到 {output_file}")


def split_text_into_segments(text, max_length):
    words = text.split()
    segments = []
    current_segment = []
    current_length = 0

    for word in words:
        # 预估每个单词的字符长度（+1 为空格）
        word_len = len(word) + 1
        if current_length + word_len > max_length:
            if current_segment:  # 避免空段
                segments.append(' '.join(current_segment))
                current_segment = [word]
                current_length = word_len
            else:
                # 单个单词超长，直接截断该单词
                segments.append(word[:max_length])
                current_segment = []
                current_length = 0
        else:
            current_segment.append(word)
            current_length += word_len

    if current_segment:
        segments.append(' '.join(current_segment))

    return segments


def encode_prompts_to_features(prompt_file, output_file, max_length, batch_size=32,
                               model_path="E:\\bird detection\\code\\MetaFormer_CLIP-long-clip\\LongCLIP\\longclip-B.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = longclip.load(model_path)
    model.eval()
    with open(prompt_file, 'r', encoding='utf-8') as f:
        prompts = [line.strip() for line in f.readlines()]
    all_segments = []
    segment_counts = []
    for prompt in prompts:
        if len(prompt) <= max_length:
            all_segments.append(prompt)
            segment_counts.append(1)
        else:
            segments = split_text_into_segments(prompt, max_length)
            all_segments.extend(segments)
            segment_counts.append(len(segments))
            print(f"分段处理超长文本: {prompt[:30]}...（原长{len(prompt)}，分为{len(segments)}段）")
    # for prompt in prompts:
    #     if len(prompt) > max_length:
    #         truncated = prompt[:max_length]
    #         processed_prompts.append(truncated)
    #         print(f"截断超长文本: {prompt[:10]}...（原长{len(prompt)}，截断后{max_length}）")
    #     else:
    #         processed_prompts.append(prompt)
    all_segment_features = []
    total = len(all_segments)
    for i in tqdm(range(0, total, batch_size), desc="Encoding segments"):
        batch_segments = all_segments[i:i+batch_size]
        text_tokens = longclip.tokenize(batch_segments).to(device)
        with torch.no_grad():
            batch_features = model.encode_text(text_tokens)
        # print(batch_features.shape)

        all_segment_features.append(batch_features[0])
        print(len(all_segment_features))
        # 清理本批次未使用的缓存
        torch.cuda.empty_cache()

    # 合并所有批次的特征
    all_segment_features = torch.cat(all_segment_features, dim=0)
    print('----',all_segment_features.shape())

    # 融合分段特征
    text_features = []
    current_idx = 0
    for count in segment_counts:
        segment_feats = all_segment_features[current_idx:current_idx + count]
        merged_feat = torch.mean(segment_feats, dim=0)  # 均值融合
        text_features.append(merged_feat)
        current_idx += count

    text_features = torch.stack(text_features, dim=0)

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    torch.save(text_features, output_file)
    print(f"特征已保存至: {output_file}，形状: {text_features.shape}")

    return text_features



if __name__ == "__main__":
    input_file = r"E:\bird detection\code\MetaFormer_CLIP-long-clip\tools\output_sentence_PAE_CUB.txt"  # 您生成的属性文件
    output_file = r"E:\bird detection\code\clip_prompts_CUB.txt"  # 输出的CLIP提示文件

    # convert_attributes_to_clip_prompts(input_file, output_file)
    encode_prompts_to_features(prompt_file=r"E:\bird detection\code\clip_prompts_CUB.txt",
                               output_file=r"E:\bird detection\code\long.pt",
                               max_length=248,batch_size=32,
                               model_path="E:\\bird detection\\code\\MetaFormer_CLIP-long-clip\\LongCLIP\\longclip-B.pt")
    # encode_prompts_to_features(output_file,
    #                            model_name="E:\\bird detection\\code\\MetaFormer_CLIP-long-clip\\LongCLIP\\longclip-B.pt")
