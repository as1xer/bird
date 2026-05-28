# 训练和测试过程

`python main.py --cfg ./configs/MetaFG_meta_2_384.yaml --local_rank 0 --batch-size 8 --tag OUTPUT_TAG --lr 5e-5 --min-lr 5e-7 --warmup-lr 5e-8 --epochs 300 --warmup-epochs 20 --dataset stanforddogs --output output --pretrain ./premodel/metafg_2_inat21_384.pth --open_simloss True  --long_clip --similarity_loss`

# tools

mPlug_Get_PAE.py ->获取对应数据集的PAE编码
Display_images_and_attributes.py -> 训练轮次对应批次对的PAE码和图片
Deeplab_Calculate_the_proportion.py -> 计算数据集的图像占比
