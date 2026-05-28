import os
import time
import argparse
import datetime
import numpy as np

import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist

from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from timm.utils import accuracy, AverageMeter

from config import get_config
from models import build_model
from data import build_loader
from lr_scheduler import build_scheduler
from optimizer import build_optimizer
from logger import create_logger
from utils import *
# from torch.utils.tensorboard import SummaryWriter
import wandb
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.colors as mcolors

# try:
#     # noinspection PyUnresolvedReferences
#     from apex import amp
# except ImportError:
#     amp = None
from models.SimilarityLoss import get_loss
import clip
from LongCLIP import longclip
from matplotlib.colors import ListedColormap

os.environ['MASTER_ADDR'] = 'localhost'
# vscode调试12345已被占用
os.environ['MASTER_PORT'] = '18183'


def parse_option():
    parser = argparse.ArgumentParser('MetaFG training and evaluation script', add_help=False)
    parser.add_argument('--cfg', type=str, required=True, metavar="FILE", help='path to config file', )
    parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs. ",
        default=None,
        nargs='+',
    )

    # easy config modification
    parser.add_argument('--batch-size', type=int, help="batch size for single GPU")
    parser.add_argument('--data-path', default='./imagenet', type=str, help='path to dataset')
    parser.add_argument('--zip', action='store_true', help='use zipped dataset instead of folder dataset')
    parser.add_argument('--cache-mode', type=str, default='part', choices=['no', 'full', 'part'],
                        help='no: no cache, '
                             'full: cache all data, '
                             'part: sharding the dataset into nonoverlapping pieces and only cache one piece')
    parser.add_argument('--resume', help='resume from checkpoint')
    parser.add_argument('--accumulation-steps', type=int, help="gradient accumulation steps")
    parser.add_argument('--use-checkpoint', action='store_true',
                        help="whether to use gradient checkpointing to save memory")
    parser.add_argument('--amp-opt-level', type=str, default='O0', choices=['O0', 'O1', 'O2'],
                        help='mixed precision opt level, if O0, no amp is used')
    parser.add_argument('--output', default='output', type=str, metavar='PATH',
                        help='root of output folder, the full path is <output>/<model_name>/<tag> (default: output)')
    parser.add_argument('--tag', help='tag of experiment')
    parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
    parser.add_argument('--throughput', action='store_true', help='Test throughput only')

    parser.add_argument('--num-workers', type=int,
                        help="num of workers on dataloader ")

    parser.add_argument('--lr', type=float, metavar='LR',
                        help='learning rate')
    parser.add_argument('--weight-decay', type=float,
                        help='weight decay (default: 0.05 for adamw)')

    parser.add_argument('--min-lr', type=float,
                        help='learning rate')
    parser.add_argument('--warmup-lr', type=float,
                        help='warmup learning rate')
    parser.add_argument('--epochs', type=int,
                        help="epochs")
    parser.add_argument('--warmup-epochs', type=int,
                        help="epochs")

    parser.add_argument('--dataset', type=str,
                        help='dataset')
    parser.add_argument('--lr-scheduler-name', type=str,
                        help='lr scheduler name,cosin linear,step')

    parser.add_argument('--pretrain', type=str,
                        help='pretrain')

    parser.add_argument('--tensorboard', action='store_true', help='using tensorboard')

    # distributed training
    parser.add_argument("--local_rank", type=int, required=True, help='local rank for DistributedDataParallel')

    # 增加是否开启相似度矩阵计算
    parser.add_argument("--open_simloss", action='store_true', help='open similarity Loss')
    # 是否打开wandb
    parser.add_argument("--open_wandb", action='store_true', help='open wandb')
    parser.add_argument("--long_clip", action='store_true', help='choose CLIP or LongCLIP')

    args, unparsed = parser.parse_known_args()

    config = get_config(args)

    return args, config


def main(config):
    wandb.init(project="cub-200"
               # resume = True
               )
    dataset_train, dataset_val, data_loader_train, data_loader_val, mixup_fn = build_loader(config)
    if config.TRAIN.OPEN_SIMLOSS:
        config.defrost()
        config.MODEL.TYPE = "MetaFG_meta_similarityloss"
        config.MODEL.NAME = "MetaFG_meta_similarityloss_2"
        config.freeze()
    logger.info(f"Creating model:{config.MODEL.TYPE}/{config.MODEL.NAME}")
    model = build_model(config)
    model.cuda()
    logger.info(str(model))

    # 删除保存的metaindex文件
    # 判断文件存不存在
    save_metaindex_path = './output/save_meta index.txt'
    if os.path.exists(save_metaindex_path):
        os.remove(save_metaindex_path)
    optimizer = build_optimizer(config, model)
    if config.AMP_OPT_LEVEL != "O0":
        model, optimizer = amp.initialize(model, optimizer, opt_level=config.AMP_OPT_LEVEL)
        print(config.AMP_OPT_LEVEL)
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[config.LOCAL_RANK], broadcast_buffers=False)
    model_without_ddp = model.module
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"number of params: {n_parameters}")
    if hasattr(model_without_ddp, 'flops'):
        flops = model_without_ddp.flops()
        logger.info(f"number of GFLOPs: {flops / 1e9}")
    lr_scheduler = build_scheduler(config, optimizer, len(data_loader_train))
    if config.AUG.MIXUP > 0.:
        # smoothing is handled with mixup label transform
        criterion = SoftTargetCrossEntropy()

        # 3.24添加sim_loss

    elif config.MODEL.LABEL_SMOOTHING > 0.:
        criterion = LabelSmoothingCrossEntropy(smoothing=config.MODEL.LABEL_SMOOTHING)
    else:
        criterion = torch.nn.CrossEntropyLoss()

    max_accuracy = 0.0
    if config.MODEL.PRETRAINED:
        load_pretained(config, model_without_ddp, logger)
        if config.EVAL_MODE:
            acc1, acc5, loss = validate(config, data_loader_val, model)
            logger.info(f"Accuracy of the network on the {len(dataset_val)} test images: {acc1:.1f}%")
            return

    if config.TRAIN.AUTO_RESUME:
        resume_file = auto_resume_helper(config.OUTPUT)
        if resume_file:
            if config.MODEL.RESUME:
                logger.warning(f"auto-resume changing resume file from {config.MODEL.RESUME} to {resume_file}")
            config.defrost()
            config.MODEL.RESUME = resume_file
            config.freeze()
            logger.info(f'auto resuming from {resume_file}')
        else:
            logger.info(f'no checkpoint found in {config.OUTPUT}, ignoring auto resume')

    if config.MODEL.RESUME:
        logger.info(f"**********normal test***********")
        max_accuracy = load_checkpoint(config, model_without_ddp, optimizer, lr_scheduler, logger)
        acc1, acc5, loss = validate(config, data_loader_val, model)
        logger.info(f"Accuracy of the network on the {len(dataset_val)} test images: {acc1:.1f}%")
        if config.DATA.ADD_META:
            logger.info(f"**********mask meta test***********")
            acc1, acc5, loss = validate(config, data_loader_val, model, mask_meta=True)
            logger.info(f"Accuracy of the network on the {len(dataset_val)} test images: {acc1:.1f}%")
        if config.EVAL_MODE:
            return

    if config.THROUGHPUT_MODE:
        throughput(data_loader_val, model, logger)
        return

    logger.info("Start training")
    start_time = time.time()
    for epoch in range(config.TRAIN.START_EPOCH, config.TRAIN.EPOCHS):
        data_loader_train.sampler.set_epoch(epoch)
        train_one_epoch_local_data(config, model, criterion, data_loader_train, optimizer, epoch, mixup_fn,
                                   lr_scheduler)
        # if dist.get_rank() == 0 and (epoch % config.SAVE_FREQ == 0 or epoch == (config.TRAIN.EPOCHS - 1)):
        #     save_checkpoint(config, epoch, model_without_ddp, max_accuracy, optimizer, lr_scheduler, logger)
        if epoch % config.SAVE_FREQ == 0 or epoch == (config.TRAIN.EPOCHS - 1):
            logger.info(f"**********normal test***********")
            acc1, acc5, loss = validate(config, data_loader_val, model, epoch)
            logger.info(f"Accuracy of the network on the {len(dataset_val)} test images: {acc1:.1f}%")
            if acc1 >= max_accuracy:
                save_checkpoint(config, epoch, model_without_ddp, acc1, optimizer, lr_scheduler, logger)
            max_accuracy = max(max_accuracy, acc1)
            logger.info(f'Max accuracy: {max_accuracy:.2f}%')
        if config.DATA.ADD_META:
            logger.info(f"**********mask meta test***********")
            acc1, acc5, loss = validate(config, data_loader_val, model, epoch, mask_meta=True)
            logger.info(f"Accuracy of the network on the {len(dataset_val)} test images: {acc1:.1f}%")
    #         data_loader_train.terminate()
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    logger.info('Training time {}'.format(total_time_str))
    wandb.close()


global_train_sequences = {}
global_train_features = {}


def train_one_epoch_local_data(config, model, criterion, data_loader, optimizer, epoch, mixup_fn, lr_scheduler,
                               tb_logger=None):
    model.train()

    if hasattr(model.module, 'cur_epoch'):
        model.module.cur_epoch = epoch
        model.module.total_epoch = config.TRAIN.EPOCHS
    optimizer.zero_grad()

    num_steps = len(data_loader)
    batch_time = AverageMeter()
    loss_meter = AverageMeter()
    norm_meter = AverageMeter()
    if (config.TRAIN.OPEN_SIMLOSS):
        similarity_loss_meter = AverageMeter()
    #########
    acc_meter = AverageMeter()
    train_accs = []
    #########
    start = time.time()
    end = time.time()
    for idx, data in enumerate(data_loader):
        if config.DATA.ADD_META:
            samples, targets, meta = data
            # meta = [m.float() for m in meta]
            # meta = torch.stack(meta,dim=0)
            # meta = meta.cuda(non_blocking=True)

            # 分割meta数据，并且存储
            if (epoch == 0):
                text_sequences, text_features, meta_index = Split_Meta_TenTkoen(meta)
                # 使用字典保存对应的文本特征，用的时候取出来
                for save_idx, item in enumerate(meta):
                    global_train_sequences[meta_index[save_idx]] = text_sequences[save_idx].detach().cpu()
                    global_train_features[meta_index[save_idx]] = text_features[save_idx].detach().cpu()
            else:
                meta_index = Get_meta_index(meta)
                # 这样是得到[2048],[308,512]
                text_sequences = torch.stack([global_train_sequences[index].cuda() for index in meta_index], dim=0)
                text_features = torch.stack([global_train_features[index].cuda() for index in meta_index], dim=0)
        else:
            samples, targets = data
            meta = None

        samples = samples.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)

        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)
        if config.DATA.ADD_META:
            if config.TRAIN.OPEN_SIMLOSS:
                _, outputs, image_features = model(samples, text_sequences)  # 4.3
            else:
                _, outputs = model(samples, text_sequences)
        else:
            _, outputs = model(samples)  # (feat, x) feat 是倒数第二层输出的特征, x 是最后一层输出的分类概率

        if config.TRAIN.ACCUMULATION_STEPS > 1:
            raise NotImplementedError  # 此分支未按照 loss_optimizer 修改
            loss = criterion(outputs, targets)

            if (config.TRAIN.OPEN_SIMLOSS):
                similarity_loss = get_loss(image_features, text_features, targets)
                loss = loss / config.TRAIN.ACCUMULATION_STEPS + similarity_loss
            else:
                loss = loss / config.TRAIN.ACCUMULATION_STEPS
            if config.AMP_OPT_LEVEL != "O0":
                with amp.scale_loss(loss, optimizer) as scaled_loss:
                    scaled_loss.backward()
                if config.TRAIN.CLIP_GRAD:
                    grad_norm = torch.nn.utils.clip_grad_norm_(amp.master_params(optimizer), config.TRAIN.CLIP_GRAD)
                else:
                    grad_norm = get_grad_norm(amp.master_params(optimizer))
            else:
                # if True:
                loss.backward()
                if config.TRAIN.CLIP_GRAD:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.TRAIN.CLIP_GRAD)
                else:
                    grad_norm = get_grad_norm(model.parameters())
            if (idx + 1) % config.TRAIN.ACCUMULATION_STEPS == 0:
                optimizer.step()
                optimizer.zero_grad()
                lr_scheduler.step_update(epoch * num_steps + idx)
        else:
            # 3.17 fix
            if (config.TRAIN.OPEN_SIMLOSS):
                critertion_loss = criterion(outputs, targets)
                similarity_loss, simrect = get_loss(image_features, text_features, targets)
                Get_simrect_picture(simrect, epoch, idx)
                Get_save_metaindex(meta_index, epoch, idx)
                # loss = critertion_loss + similarity_loss
                loss = critertion_loss + config.MODEL.SIM_LOSS_WEIGHT * similarity_loss
            else:
                loss = criterion(outputs, targets)

            optimizer.zero_grad()

            if config.AMP_OPT_LEVEL != "O0":
                with amp.scale_loss(loss, optimizer) as scaled_loss:
                    scaled_loss.backward()
                if config.TRAIN.CLIP_GRAD:
                    grad_norm = torch.nn.utils.clip_grad_norm_(amp.master_params(optimizer), config.TRAIN.CLIP_GRAD)
                else:
                    grad_norm = get_grad_norm(amp.master_params(optimizer))
            else:
                # if True:
                loss.backward()
                if config.TRAIN.CLIP_GRAD:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.TRAIN.CLIP_GRAD)
                else:
                    grad_norm = get_grad_norm(model.parameters())
            optimizer.step()
            lr_scheduler.step_update(epoch * num_steps + idx)

        acc, acc2 = accuracy(outputs, targets.argmax(dim=1), topk=(1, 5))
        acc = reduce_tensor(acc)
        acc_meter.update(acc.item(), targets.size(0))

        torch.cuda.synchronize()

        loss_meter.update(loss.item(), targets.size(0))
        norm_meter.update(grad_norm)
        batch_time.update(time.time() - end)
        if config.TRAIN.OPEN_SIMLOSS:
            similarity_loss_meter.update(similarity_loss.item(), targets.size(0))
        end = time.time()
        if idx % config.PRINT_FREQ == 0:
            lr = optimizer.param_groups[0]['lr']
            memory_used = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            etas = batch_time.avg * (num_steps - idx)
            if (config.TRAIN.OPEN_SIMLOSS):
                logger.info(
                    f'Train: [{epoch}/{config.TRAIN.EPOCHS}][{idx}/{num_steps}]\t'
                    f'eta {datetime.timedelta(seconds=int(etas))} lr {lr:.6f}\t'
                    f'time {batch_time.val:.4f} ({batch_time.avg:.4f})\t'
                    f'loss {loss_meter.val:.4f} ({loss_meter.avg:.4f})\t'
                    f'simloss {similarity_loss_meter.val:.4f} ({similarity_loss_meter.avg:.4f}) \t'
                    f'tran_acc {acc_meter.avg / 100:.4f} \t'
                    f'grad_norm {norm_meter.val:.4f} ({norm_meter.avg:.4f})\t'
                    f'mem {memory_used:.0f}MB')
            else:
                logger.info(
                    f'Train: [{epoch}/{config.TRAIN.EPOCHS}][{idx}/{num_steps}]\t'
                    f'eta {datetime.timedelta(seconds=int(etas))} lr {lr:.6f}\t'
                    f'time {batch_time.val:.4f} ({batch_time.avg:.4f})\t'
                    f'loss {loss_meter.val:.4f} ({loss_meter.avg:.4f})\t'
                    f'tran_acc {acc_meter.avg / 100:.4f} \t'
                    f'grad_norm {norm_meter.val:.4f} ({norm_meter.avg:.4f})\t'
                    f'mem {memory_used:.0f}MB')
    epoch_time = time.time() - start
    logger.info(f"EPOCH {epoch} training takes {datetime.timedelta(seconds=int(epoch_time))}")
    if (config.TRAIN.OPEN_SIMLOSS):
        wandb.log({"train_acc": acc_meter.avg / 100,
                   "train_loss": loss_meter.avg,
                   "lr": optimizer.param_groups[0]['lr'],
                   "sim_loss": similarity_loss_meter.avg,
                   "epoch": epoch})
    else:
        wandb.log({"train_acc": acc_meter.avg / 100,
                   "train_loss": loss_meter.avg,
                   "lr": optimizer.param_groups[0]['lr'],
                   "epoch": epoch})


global_test_sequences = {}


@torch.no_grad()
def validate(config, data_loader, model, epoch, mask_meta=False):
    criterion = torch.nn.CrossEntropyLoss()
    model.eval()

    batch_time = AverageMeter()
    loss_meter = AverageMeter()
    acc1_meter = AverageMeter()
    acc5_meter = AverageMeter()

    end = time.time()
    for idx, data in enumerate(data_loader):
        if config.DATA.ADD_META:
            images, target, meta = data
            # meta = [m.float() for m in meta]
            # meta = torch.stack(meta, dim=0)
            # if mask_meta:
            #     meta = torch.zeros_like(meta)
            # meta = meta.cuda(non_blocking=True)

            # 分割meta数据，并且存储
            if (epoch == 0):
                text_sequences, text_features, meta_index = Split_Meta_TenTkoen(meta)
                for save_idx, item in enumerate(images):
                    global_test_sequences[meta_index[save_idx]] = text_sequences[save_idx].detach().cpu()
            else:
                meta_index = Get_meta_index(meta)
                text_sequences = torch.stack([global_test_sequences[index].cuda() for index in meta_index], dim=0)
                # text_sequences.reshape[len(meta_index),-1]
                # # 将保存的文本特征转换为张量
                # text_sequences = [torch.tensor(text_sequence) for text_sequence in text_sequences]

        else:
            images, target = data
            meta = None

        images = images.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)

        if config.DATA.ADD_META:
            if config.TRAIN.OPEN_SIMLOSS:
                _, output, image_features = model(images, text_sequences)  # 4.3
            else:
                _, output = model(images, text_sequences)
        else:
            output = model(images)

        # measure accuracy and record loss
        loss = criterion(output, target)
        acc1, acc5 = accuracy(output, target, topk=(1, 5))

        acc1 = reduce_tensor(acc1)
        acc5 = reduce_tensor(acc5)
        loss = reduce_tensor(loss)

        loss_meter.update(loss.item(), target.size(0))
        acc1_meter.update(acc1.item(), target.size(0))
        acc5_meter.update(acc5.item(), target.size(0))

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if idx % config.PRINT_FREQ == 0:
            memory_used = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            logger.info(
                f'Test: [{idx}/{len(data_loader)}]\t'
                f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                f'Loss {loss_meter.val:.4f} ({loss_meter.avg:.4f})\t'
                f'Acc@1 {acc1_meter.val / 100:.3f} ({acc1_meter.avg / 100:.3f})\t'
                f'Acc@5 {acc5_meter.val / 100:.3f} ({acc5_meter.avg / 100:.3f})\t'
                f'Mem {memory_used:.0f}MB')
    logger.info(f' * Acc@1 {acc1_meter.avg / 100:.3f} Acc@5 {acc5_meter.avg / 100:.3f}')
    wandb.log({"val_acc1": acc1_meter.avg / 100,
               "val_acc5": acc5_meter.avg / 100,
               "val_loss": loss_meter.avg,
               "epoch": epoch
               })
    return acc1_meter.avg, acc5_meter.avg, loss_meter.avg


@torch.no_grad()
def throughput(data_loader, model, logger):
    model.eval()

    for idx, (images, _) in enumerate(data_loader):
        images = images.cuda(non_blocking=True)
        batch_size = images.shape[0]
        for i in range(50):
            model(images)
        torch.cuda.synchronize()
        logger.info(f"throughput averaged with 30 times")
        tic1 = time.time()
        for i in range(30):
            model(images)
        torch.cuda.synchronize()
        tic2 = time.time()
        logger.info(f"batch_size {batch_size} throughput {30 * batch_size / (tic2 - tic1)}")
        return


@torch.no_grad()
def Split_Meta_TenTkoen(meta):
    meta_index = []
    text_sequences = []
    text_features = []
    if (len(meta[0]) >= 50):
        # 分割meta数据

        if config.TRAIN.LONG_CLIP:
            num = 3
        else:
            num = 10

        for meta_data in meta:
            # print(len(meta_data))
            metaindex, features = meta_data.split('!!')
            meta_index.append(metaindex)
            features = features.split(',')

            # 计算四等分的长度
            quarter_index = len(features) // num
            if (len(features) % num > 5):
                quarter_index += 1

                # 划分为多个字符串
            quarters = [','.join(features[i * quarter_index + 2:(i + 1) * quarter_index + 2]) for i in range(num)]

            # Tokenize每个部分
            tokens = [clip_tokenize.tokenize(quarter).cuda().long() for quarter in quarters]
            one_sequence = []
            one_feature = []
            # 对每一块token做encoder
            for token in tokens:
                text_sequence, text_feature = clip_model.encode_text(
                    token)  # [1,77,512],[1,512] torch.Size([1, 248, 512]) torch.Size([1, 512])
                # print(text_sequence.shape,text_feature.shape)
                one_sequence.append(text_sequence)
                one_feature.append(text_feature)
            one_sequence_mean = torch.mean(torch.stack(one_sequence, dim=0), dim=0, keepdim=True)  # [1,1,77,512]
            if config.TRAIN.LONG_CLIP:
                one_sequence_mean = one_sequence_mean.reshape(1, 248, 512)
            else:
                one_sequence_mean = one_sequence_mean.reshape(1, 77, 512)
            one_feature_mean = torch.mean(torch.stack(one_feature, dim=0), dim=0, keepdim=True)  # [1,1,512]
            one_feature_mean = one_feature_mean.reshape(1, 512)
            text_sequences.append(one_sequence_mean)
            text_features.append(one_feature_mean)
        # 组合为一个tensor
        # text_sequences = torch.cat(text_sequences, dim=0)# [b，77,512]
        # text_features = torch.cat(text_features, dim=0)  # [b,512]
    else:
        # 不用进行分割的meta数据
        for meta_data in meta:
            # print(len(meta_data))
            metaindex, meta = meta_data.split('!!')
            meta_index.append(metaindex)

            metatoken = clip_tokenize.tokenize(meta).cuda()
            text_sequence, text_feature = clip_model.encode_text(metatoken)
            text_features.append(text_feature)
            text_sequences.append(text_sequence)
    # 组合为一个tensor
    text_sequences = torch.cat(text_sequences, dim=0)  # [b，77,512]
    text_features = torch.cat(text_features, dim=0)  # [b,512]          
    text_features = text_features.float()
    text_sequences = text_sequences.float()

    return text_sequences, text_features, meta_index


def Get_meta_index(meta):
    """
    获取meta存储的数据的索引
    """
    meta_index = []
    for meta_data in meta:
        metaindex, _ = meta_data.split('!!')
        meta_index.append(metaindex)
    return meta_index


def Get_simrect_picture(simrect, epoch, idx):
    """
    保存相似度矩阵的热力图,以batch为准,同时保存meta_index,方便后边对数据进行查看
    """
    # 计算每行的最大值位置
    max_indices = np.argmax(simrect, axis=1)
    # 创建自定义的颜色映射
    cmap = sns.color_palette("viridis", as_cmap=True)
    cmap_max = ListedColormap(['yellow'])
    if (1 and gpu_mem < 20):
        plt.figure(figsize=(10, 10))
        # sns.heatmap(simrect, annot=True, fmt='.3f', cmap=custom_cmap, mask=~mask)
        # 显示原始热力图
        sns.heatmap(simrect, annot=True, fmt='.3f', cmap=cmap)
        # 覆盖每行的最大值
        for i in range(len(max_indices)):
            plt.gca().add_patch(plt.Rectangle((max_indices[i], i), 1, 1, fill=False, edgecolor='yellow', lw=3))
        plt.title("Similarity Matrix")
        plt.xlabel("Text Features")
        plt.ylabel("Image Features")
        plt.savefig(f"./output/epoch_{epoch}_simrect_{idx}.png")
        plt.close()
    elif ((epoch + 1) % 50 == 0 and gpu_mem > 20):
        # simrect = Normalize_SimRect(simrect)
        plt.figure(figsize=(30, 30))
        # 显示原始热力图
        sns.heatmap(simrect, annot=True, fmt='.3f', cmap=cmap)
        # 覆盖每行的最大值
        for i in range(len(max_indices)):
            plt.gca().add_patch(plt.Rectangle((max_indices[i], i), 1, 1, fill=False, edgecolor='yellow', lw=3))
        plt.title("Similarity Matrix")
        plt.xlabel("Text Features")
        plt.ylabel("Image Features")
        plt.savefig(f"./output/epoch_{epoch}_simrect_{idx}.png")
        plt.close()
    else:
        return


def Get_save_metaindex(meta_index, epoch, idx):
    """
    保存meta_index
    """
    with open(f"./output/save_metaindex.txt", "a") as f:
        f.write(f"Epcho:{epoch}_{idx}\n")
        for item in meta_index:
            f.write(item)
            f.write("\n")
        f.write("\n")
    f.close()
    return


if __name__ == '__main__':
    _, config = parse_option()

    # 设置启用CLIP还是LongCLIP
    if config.TRAIN.LONG_CLIP:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if torch.cuda.is_available():
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        clip_model, preprocess = longclip.load("./LongCLIP/longclip-B.pt", device=device)
        clip_tokenize = longclip
        print("--------------------------model use LongCLIP----------------------")
    else:
        clip_model, preprocess = clip.load("ViT-B/32")
        clip_tokenize = clip
        print("---------------------model use CLIP-------------------------")

    if config.AMP_OPT_LEVEL != "O0":
        assert amp is not None, "amp not installed!"

    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ['WORLD_SIZE'])
        print(f"RANK and WORLD_SIZE in environ: {rank}/{world_size}")
    else:
        rank = 0
        world_size = 1
    torch.cuda.set_device(config.LOCAL_RANK)
    # torch.distributed.init_process_group(backend='nccl', init_method='env://', world_size=world_size, rank=rank)
    # torch.distributed.barrier()

    seed = config.SEED + dist.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    # linear scale the learning rate according to total batch size, may not be optimal
    linear_scaled_lr = config.TRAIN.BASE_LR * config.DATA.BATCH_SIZE * dist.get_world_size() / 512.0
    linear_scaled_warmup_lr = config.TRAIN.WARMUP_LR * config.DATA.BATCH_SIZE * dist.get_world_size() / 512.0
    linear_scaled_min_lr = config.TRAIN.MIN_LR * config.DATA.BATCH_SIZE * dist.get_world_size() / 512.0
    # gradient accumulation also need to scale the learning rate
    if config.TRAIN.ACCUMULATION_STEPS > 1:
        linear_scaled_lr = linear_scaled_lr * config.TRAIN.ACCUMULATION_STEPS
        linear_scaled_warmup_lr = linear_scaled_warmup_lr * config.TRAIN.ACCUMULATION_STEPS
        linear_scaled_min_lr = linear_scaled_min_lr * config.TRAIN.ACCUMULATION_STEPS
    config.defrost()
    config.TRAIN.BASE_LR = linear_scaled_lr
    config.TRAIN.WARMUP_LR = linear_scaled_warmup_lr
    config.TRAIN.MIN_LR = linear_scaled_min_lr
    config.freeze()

    os.makedirs(config.OUTPUT, exist_ok=True)
    logger = create_logger(output_dir=config.OUTPUT, dist_rank=dist.get_rank(), name=f"{config.MODEL.NAME}",
                           local_rank=config.LOCAL_RANK)

    if dist.get_rank() == 0:
        path = os.path.join(config.OUTPUT, "config.json")
        with open(path, "w") as f:
            f.write(config.dump())
        logger.info(f"Full config saved to {path}")

    # print config
    logger.info(config.dump())

    main(config)
