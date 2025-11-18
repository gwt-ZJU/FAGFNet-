# -*- coding:utf-8 -*-
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim
from utils.Data_Load import *
import warnings
warnings.filterwarnings("ignore")
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import yaml
from utils.random_seed import setup_seed
from utils.loss_fuction import CE_Loss, Dice_loss, Focal_Loss,weights_init
from torchmetrics import JaccardIndex, Accuracy
from torchmetrics.segmentation import MeanIoU
"""
加载模型
"""
from nets.unet.unet import Unet
"""
使用的数据加载
1.分两种情况进行，只需在yaml进行修改
"""
def Load_Data(train_inf,val_inf,Data_root_path,train_batch_size=64,val_batch_size=64,num_threads=4):
    train_eii = DataSource(batch_size=train_batch_size, Datainf=train_inf, Data_root_path=Data_root_path)
    train_pipe = SourcePipeline(batch_size=train_batch_size, num_threads=num_threads, device_id=0, external_data=train_eii,
                                load_type='train')
    train_iter = CustomDALIGenericIterator(len(train_eii) / train_batch_size, pipelines=[train_pipe],
                                           output_map=['img','label','index'],
                                           last_batch_padded=False,
                                           size=len(train_eii),
                                           last_batch_policy=LastBatchPolicy.PARTIAL,
                                           auto_reset=True)
    val_eii = DataSource(batch_size=val_batch_size, Datainf=val_inf, Data_root_path=Data_root_path)
    val_pipe = SourcePipeline(batch_size=val_batch_size, num_threads=num_threads, device_id=0, external_data=val_eii,
                                load_type='val')
    val_iter = CustomDALIGenericIterator(len(val_eii) / val_batch_size, pipelines=[val_pipe],
                                           output_map=['img','label','index'],
                                           last_batch_padded=False,
                                           size=len(val_eii),
                                           last_batch_policy=LastBatchPolicy.PARTIAL,
                                           auto_reset=True)

    train_loader = train_iter
    val_loader = val_iter
    return train_loader,val_loader


if __name__ == '__main__':
    Data_root_path = 'Dataset/All_Crack'
    train_inf_path = 'Dataset/All_Crack/lq_train.txt'
    val_inf_path = 'Dataset/All_Crack/lq_val.txt'
    # Data_root_path = '../Dataset'
    # train_inf_path = '../Dataset/Road_Dataset/fuse_train.txt'
    # val_inf_path = '../Dataset/Road_Dataset/fuse_val.txt'
    with open(train_inf_path, 'r', encoding='utf-8') as file:
        train_inf = file.read().splitlines()
    with open(val_inf_path, 'r', encoding='utf-8') as file:
        val_inf = file.read().splitlines()
    """
    循环进行对config文件进行训练
    """
    config_path = 'configs/other_models.yaml'
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    for cfg in config:
        torch.cuda.empty_cache()
        config_name = config_path.split('/')[1].replace('.yaml', '')
        setup_seed(cfg['seed'])
        if config_name == 'other_models':
            if cfg['model']['name'] == 'Unet':
                model = Unet(num_classes=2,pretrained=True).cuda()
                experiment_name = str(cfg['model']['name'])

        """
        定义损失函数、模型参数
        """
        iou_metric = MeanIoU(num_classes=2, input_format='index', per_class=True).cuda()
        # iou_metric = JaccardIndex(num_classes=2, task="multiclass").cuda()
        accuracy_metric = Accuracy(task="multiclass", num_classes=2, ignore_index=None).cuda()
        if cfg['optimizer'] == 'adamw':
            try:
                optimizer = optim.AdamW(model.parameters(), lr=cfg['learning_rate'], betas=(cfg['momentum'], 0.99),eps=float(cfg['eps']), weight_decay=float(cfg['weight_decay']))
            except:
                optimizer = optim.AdamW(model.parameters(), lr=cfg['learning_rate'], eps=float(cfg['eps']),weight_decay=float(cfg['weight_decay']))
        elif cfg['optimizer'] == 'adam':
            optimizer = optim.Adam(model.parameters(), lr=cfg['learning_rate'], eps=float(cfg['eps']),weight_decay=float(cfg['weight_decay']))
        if cfg['scheduler_flag']:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=cfg['train_epoch'], eta_min=cfg['eta_min'])

        model_path = os.path.join('model_pth', config_name)
        if not os.path.exists(model_path):
            os.makedirs(model_path)
        model_weight_path = os.path.join(model_path, experiment_name + '.pth')
        """
        数据加载
        """
        train_loader, val_loader = Load_Data(train_inf=train_inf, val_inf=val_inf, Data_root_path=Data_root_path,
                                             train_batch_size=cfg['train_batch_size'],
                                             val_batch_size=cfg['val_batch_size'], num_threads=8)
        train_numbers, val_numbers = len(train_inf), len(val_inf)
        """
        训练
        """
        writer = SummaryWriter("exp/" + config_path.split('/')[1].replace('.yaml', '') + '/' + experiment_name,flush_secs=60)
        print('*********************{}开始训练*********************'.format(experiment_name))
        best_ACC = 0.0
        for epoch in range(cfg['train_epoch']):
            sum_train_loss = 0.0
            all_accuracy = 0.0
            all_miou = 0.0
            road_iou = 0.0

            model.train()
            train_bar = tqdm(train_loader,total=int(train_loader.__len__()), file=sys.stdout, ncols=200, position=0)
            for step, batch in enumerate(train_bar):
                """
                每次开始前将梯度清零
                """
                optimizer.zero_grad()
                img, label, index = batch['img'], batch['label'].long(), batch['index']
                output = model(img)
                if cfg['Focal_Loss']:
                    loss = Focal_Loss(output, label)
                elif cfg['CE_Loss']:
                    loss = CE_Loss(output, label)
                if cfg['dice_loss']:
                    loss = loss + Dice_loss(output, label)
                loss.backward()
                optimizer.step()
                """
                计算训练期间的指标值
                """
                predictions = torch.argmax(output, dim=1)
                mIoU = iou_metric(predictions, label)
                accuracy = accuracy_metric(predictions, label)
                sum_train_loss = sum_train_loss + loss.item()
                all_accuracy = all_accuracy + accuracy.item()
                all_miou = all_miou + mIoU.mean().item()
                road_iou = road_iou + mIoU[1].item()
                train_bar.desc = '训练阶段==> Loss:{:.3f}'.format(loss.item())
            if cfg['scheduler_flag']:
                scheduler.step()
            epoch_times = step + 1
            print(' [Train epoch {}] 训练阶段平均指标======>Loss:{:.3f} ACC:{:.3F} mIoU:{:.3F} road_iou:{:.3F}'.format(epoch + 1,sum_train_loss / epoch_times,all_accuracy / epoch_times,all_miou / epoch_times,road_iou/epoch_times))
            # 绘制总风险Loss
            writer.add_scalar('训练指标/Loss', round(sum_train_loss / epoch_times, 4), epoch + 1)
            writer.add_scalar('训练指标/ACC', round(all_accuracy / epoch_times, 4), epoch + 1)
            writer.add_scalar('训练指标/mIoU', round(all_miou / epoch_times, 4), epoch + 1)
            writer.add_scalar('训练指标/crack_iou', round(road_iou / epoch_times, 4), epoch + 1)

            """
            进入评估阶段
            """
            if (epoch + 1) % cfg['train_val_times'] == 0:
                sum_val_loss = 0.0
                all_accuracy = 0.0
                all_miou = 0.0
                road_iou = 0.0
                model.eval()
                with torch.no_grad():
                    val_bar = tqdm(val_loader, file=sys.stdout, ncols=200, position=0)
                    output_map = []
                    label_map = []
                    for step, batch in enumerate(val_bar):
                        optimizer.zero_grad()
                        img, label, index = batch['img'], batch['label'].long(), batch['index']
                        output = model(img)
                        if cfg['Focal_Loss']:
                            loss = Focal_Loss(output, label)
                        elif cfg['CE_Loss']:
                            loss = CE_Loss(output, label)
                        if cfg['dice_loss']:
                            loss = loss + Dice_loss(output, label)
                        """
                        计算训练期间的指标值
                        """
                        predictions = torch.argmax(output, dim=1)
                        mIoU = iou_metric(predictions, label)
                        accuracy = accuracy_metric(predictions, label)
                        sum_train_loss = sum_train_loss + loss.item()
                        all_accuracy = all_accuracy + accuracy.item()
                        all_miou = all_miou + mIoU.mean().item()
                        road_iou = road_iou + mIoU[1].item()
                        sum_val_loss = sum_val_loss + loss.item()
                    epoch_times = step + 1
                    print(' [Train epoch {}] 验证阶段平均指标======>Loss:{:.3f} ACC:{:.3F} mIoU:{:.3F} road_iou:{:.3F}'.format(epoch + 1,sum_train_loss / epoch_times,all_accuracy / epoch_times,all_miou / epoch_times,road_iou/epoch_times))

                    writer.add_scalar('验证指标/Loss', round(sum_train_loss / epoch_times, 4), epoch + 1)
                    writer.add_scalar('验证指标/ACC', round(all_accuracy / epoch_times, 4), epoch + 1)
                    writer.add_scalar('验证指标/mIoU', round(all_miou / epoch_times, 4), epoch + 1)
                    writer.add_scalar('验证指标/crack_iou', round(road_iou / epoch_times, 4), epoch + 1)

                    if (best_ACC <= all_accuracy / epoch_times):
                        best_ACC = all_accuracy / epoch_times
                        torch.save(model.state_dict(), model_weight_path)


