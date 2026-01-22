import os
import argparse
import random
import numpy as np
import torch
import torch.optim as opt
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from dataset1 import FullDataset
from SAM2UNet import SAM2UNet
#from BSSAM2UNet import SAM2UNet
from SAM2UNet_no_WT import SAM2UNet_noWT
import warnings
from torchsampler import ImbalancedDatasetSampler
warnings.simplefilter('ignore')

parser = argparse.ArgumentParser("SAM2-UNet")
parser.add_argument("--hiera_path", type=str,  default=r"/root/lww/SAM2-UNet-main/sam2_configs/sam2_hiera_l.yaml",
                    help="D:\SAM2\SAM2-UNet-main\sam2_configs\sam2_hiera_l.yaml")
parser.add_argument("--train_image_path", type=str, default= r"/root/autodl-tmp/dataset/yindaojing/images",
                    help="D:\SAM2\SAM2-UNet-main\dataset\images")
parser.add_argument("--train_mask_path", type=str, default=r"/root/autodl-tmp/dataset/yindaojing/masks",
                    help="D:\SAM2\SAM2-UNet-main\dataset\masks")
parser.add_argument('--save_path', type=str, default=r'/root/lww/SAM2-UNet-main/BS_save_model/',
                    help="Path to store the checkpoint (default: '/root/lww/SAM2-UNet-main/save_model')")
parser.add_argument("--epoch", type=int, default=50, 
                    help="training epochs")
parser.add_argument("--lr", type=float, default=0.001, help="learning rate")
parser.add_argument("--batch_size", default=12, type=int)
parser.add_argument("--weight_decay", default=5e-4, type=float)

parser.add_argument("--checkpoint_path", type=str, default=r"/root/lww/SAM2-UNet-main/sam2_hiera_large.pt",
                    help="Path to the pre-trained model checkpoint (.pt file)")

args = parser.parse_args()

def mixup_data(x, y, alpha=1.0):
    """Perform mixup on the input data and labels."""
    if alpha > 0:
        # 生成一个随机的lambda值
        lam = np.random.beta(alpha, alpha)
        batch_size = x.size(0)
        index = torch.randperm(batch_size).cuda()  # 创建随机索引
        mixed_x = lam * x + (1 - lam) * x[index, :]
        mixed_y = lam * y + (1 - lam) * y[index, :]
        return mixed_x, mixed_y, lam
    else:
        return x, y, 1.0


def     structure_loss(pred, mask):
    weit = 1 + 5*torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce = (weit*wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))
    pred = torch.sigmoid(pred)
    inter = ((pred * mask)*weit).sum(dim=(2, 3))
    union = ((pred + mask)*weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1)/(union - inter+1)
    return (wbce + wiou).mean()


def main(args):    
    dataset = FullDataset(args.train_image_path, args.train_mask_path, 352, mode='train')
    dataloader = DataLoader(dataset,batch_size=args.batch_size, shuffle=True, num_workers=8)
   # dataloader = DataLoader(dataset,batch_size=args.batch_size,  num_workers=8)
    device = torch.device("cuda")
    #model = SAM2UNet(args.hiera_path)
    model = SAM2UNet()
    model.to(device)
    optim = opt.AdamW([{"params":model.parameters(), "initia_lr": args.lr}], lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optim, args.epoch, eta_min=1.0e-7)
    os.makedirs(args.save_path, exist_ok=True)
    for epoch in range(args.epoch):
        for i, batch in enumerate(dataloader):
            x = batch['image']
            target = batch['label']
            x = x.to(device)
            target = target.to(device)
            # Apply mixup
            #x, target, lam = mixup_data(x, target, alpha=1.0)
            optim.zero_grad()
            pred0, pred1, pred2 = model(x)
            loss0 = structure_loss(pred0, target)
            loss1 = structure_loss(pred1, target)
            loss2 = structure_loss(pred2, target)
            loss = loss0 + loss1 + loss2
            loss.backward()
            optim.step()
            if i % 50 == 0:
                print("epoch:{}-{}: loss:{}".format(epoch + 1, i + 1, loss.item()))
                
        scheduler.step()
        if (epoch+1) % 5 == 0 or (epoch+1) == args.epoch:
            torch.save(model.state_dict(), os.path.join(args.save_path, 'SAM2-UNet-%d.pth' % (epoch + 1)))
            print('[Saving Snapshot:]', os.path.join(args.save_path, 'SAM2-UNet-%d.pth'% (epoch + 1)))




if __name__ == "__main__":
    # seed_torch(1024)
    main(args)