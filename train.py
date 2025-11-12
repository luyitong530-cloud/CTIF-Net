#encoding=utf-8
import argparse
import os

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from torch.optim import lr_scheduler

from evaluate.data import get_loader
from model.EMSDIFNet import EMSDIFNet
from utils.func import AvgMeter

parser = argparse.ArgumentParser()
parser.add_argument('--epoch', type=int, default=30, help='epoch number')
parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
parser.add_argument('--step_size', type=int, default=20, help='step size')
parser.add_argument('--batchsize', type=int, default=4, help='batch size')
parser.add_argument('--trainsize', type=int, default=224, help='input size')
parser.add_argument('--trainset', type=str, default='DUTS-TR', help='training  dataset')
parser.add_argument('--mae_model_path', type=str, default='./models/checkpoint/mae_pretrain_vit_large.pth', help='mae pre-trained model path')

args = parser.parse_args()
print("====================config file is >>>>>>>> "+str(args))

#  backbone
dataset_path = './data/TrainDataset/'


image_root = dataset_path + args.trainset + '/DUTS-TR-Image/'
gt_root = dataset_path + args.trainset + '/DUTS-TR-Mask/'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = EMSDIFNet(args).to(device)

result_file_name = 'evaluate_test_results'
model_save_path = './models/'
os.makedirs(model_save_path,exist_ok=True)


# training
train_loader = get_loader(image_root, gt_root, batchsize=args.batchsize, trainsize=args.trainsize)
total_step = len(train_loader)
params = model.parameters()
optimizer = torch.optim.SGD(params, args.lr, momentum=0.9, weight_decay=5e-4)
scheduler = lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=0.1)

sobel_kernel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
sobel_kernel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], dtype=torch.float32, device=device).view(1, 1, 3, 3)


def gradient_map(x: torch.Tensor) -> torch.Tensor:
    channels = x.shape[1]
    weight_x = sobel_kernel_x.to(x.device, dtype=x.dtype).expand(channels, 1, 3, 3)
    weight_y = sobel_kernel_y.to(x.device, dtype=x.dtype).expand(channels, 1, 3, 3)
    grad_x = F.conv2d(x, weight_x, padding=1, groups=channels)
    grad_y = F.conv2d(x, weight_y, padding=1, groups=channels)
    return torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)


def normalize_map(x: torch.Tensor) -> torch.Tensor:
    max_val = torch.amax(x, dim=(1, 2, 3), keepdim=True)
    return x / (max_val + 1e-6)


def dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    numerator = 2 * torch.sum(pred * target, dim=(1, 2, 3)) + eps
    denominator = torch.sum(pred + target, dim=(1, 2, 3)) + eps
    return 1 - torch.mean(numerator / denominator)


def iou_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    intersection = torch.sum(pred * target, dim=(1, 2, 3)) + eps
    union = torch.sum(pred + target - pred * target, dim=(1, 2, 3)) + eps
    return 1 - torch.mean(intersection / union)


def build_edge_targets(gt: torch.Tensor, feature_shapes):
    targets = []
    for size in feature_shapes:
        resized = F.interpolate(gt, size=size, mode='bilinear', align_corners=False)
        edge = normalize_map(gradient_map(resized))
        targets.append(edge)
    return targets


def cascade_loss(features):
    d1, d2, d3, d4 = features
    loss = 0.0
    loss += 0.2 * torch.mean(torch.abs(F.interpolate(d4, size=d3.shape[2:], mode='bilinear', align_corners=False) - d3))
    loss += 0.1 * torch.mean(torch.abs(F.interpolate(d3, size=d2.shape[2:], mode='bilinear', align_corners=False) - d2))
    loss += 0.05 * torch.mean(torch.abs(F.interpolate(d2, size=d1.shape[2:], mode='bilinear', align_corners=False) - d1))
    return loss


def edge_loss(edge_preds, edge_targets):
    total_loss = 0.0
    for idx, (pred, target) in enumerate(zip(edge_preds, edge_targets)):
        grad_pred = normalize_map(gradient_map(pred))
        bce = F.binary_cross_entropy(pred, target)
        dice = dice_loss(pred, target)
        grad_bce = F.binary_cross_entropy(grad_pred, target)
        loss = bce + dice + 0.3 * grad_bce
        if idx == 3:
            loss += torch.mean(torch.abs(pred))
        total_loss += loss
    return total_loss


def alignment_loss(saliency: torch.Tensor, reference_target: torch.Tensor) -> torch.Tensor:
    saliency_grad = normalize_map(gradient_map(saliency))
    return F.binary_cross_entropy(saliency_grad, reference_target)


global_step = 0

# training
for epoch in range(0, args.epoch):

    loss_sal_record = AvgMeter()
    loss_edge_record = AvgMeter()
    loss_total_record = AvgMeter()
    model.train()

    for i, pack in enumerate(train_loader, start=1):

        optimizer.zero_grad()
        images, gts, _ = pack
        images = Variable(images).to(device)
        gts = Variable(gts).to(device)

        outputs = model(images)
        saliency = outputs['saliency']
        edge_preds = outputs['edge_probs']
        refined_feats = outputs['refined_feats']

        edge_targets = build_edge_targets(gts, [p.shape[2:] for p in edge_preds])

        saliency_loss_val = F.binary_cross_entropy(saliency, gts) + iou_loss(saliency, gts)
        edge_loss_val = edge_loss(edge_preds, edge_targets)

        saliency_down = F.interpolate(saliency, size=edge_preds[0].shape[2:], mode='bilinear', align_corners=False)
        align_loss_val = 0.5 * alignment_loss(saliency_down, edge_targets[0])
        cascade_loss_val = cascade_loss(refined_feats)

        if global_step < 5000:
            loss = saliency_loss_val + edge_loss_val
        else:
            loss = saliency_loss_val + edge_loss_val + align_loss_val + cascade_loss_val

        loss.backward()
        optimizer.step()

        loss_sal_record.update(saliency_loss_val.item(), images.size(0))
        loss_edge_record.update(edge_loss_val.item(), images.size(0))
        loss_total_record.update(loss.item(), images.size(0))

        global_step += 1

        if i % 50 == 0 or i == total_step:
            print('Epoch [{:03d}/{:03d}] Step [{:04d}/{:04d}]  L_sal: {:.4f}  L_edge: {:.4f}  L_total: {:.4f}'.format(
                epoch, args.epoch, i, total_step, loss_sal_record.show(), loss_edge_record.show(), loss_total_record.show()))

    scheduler.step()


save_model_path = model_save_path + 'EMSDIFNet_w_.pth'
torch.save(model.state_dict(), save_model_path)
print(" save model success!")


print(" Congratulation! Training finished!!!")
