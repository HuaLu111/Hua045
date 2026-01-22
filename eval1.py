import os
import cv2
import py_sod_metrics
import argparse
import torch
import numpy as np
from tqdm import tqdm
from collections import OrderedDict
import pandas as pd

from torch.optim import SGD, Adam, AdamW
FM = py_sod_metrics.Fmeasure()
WFM = py_sod_metrics.WeightedFmeasure()
SM = py_sod_metrics.Smeasure()
EM = py_sod_metrics.Emeasure()
MAE = py_sod_metrics.MAE()
MSIOU = py_sod_metrics.MSIoU()

# 计算BER，并且计算准确性（accuracy）、精度（precision）和召回率（recall）
def calc_metrics(y_pred, y_true):
    batchsize = y_true.shape[0]
    y_pred, y_true = y_pred.permute(0, 2, 3, 1).squeeze(-1), y_true.permute(0, 2, 3, 1).squeeze(-1)
    with torch.no_grad():
        assert y_pred.shape == y_true.shape
        pos_err, neg_err, ber, acc, precision_total, recall_total = 0, 0, 0, 0, 0, 0
        y_true = y_true.cpu().numpy()
        y_pred = y_pred.cpu().numpy()
        for i in range(batchsize):
            true = y_true[i].flatten()
            pred = y_pred[i].flatten()

            TP, TN, FP, FN = get_binary_classification_metrics(pred * 255,
                                                                     true * 255, 125)
            pos_err += (1 - TP / (TP + FN)) * 100
            neg_err += (1 - TN / (TN + FP)) * 100

            # 计算准确性（accuracy）、精度（precision）和召回率（recall）
            accuracy = (TP + TN) / (TP + TN + FP + FN)
            precision_batch = TP / (TP + FP) if (TP + FP) > 0 else 0
            recall_batch = TP / (TP + FN) if (TP + FN) > 0 else 0

            acc += accuracy
            precision_total += precision_batch
            recall_total += recall_batch

    return pos_err / batchsize, neg_err / batchsize, (pos_err + neg_err) / 2 / batchsize, acc / batchsize, precision_total / batchsize, recall_total / batchsize

def get_binary_classification_metrics(pred, gt, threshold=None):
    if threshold is not None:
        gt = (gt > threshold)
        pred = (pred > threshold)
    TP = np.logical_and(gt, pred).sum()
    TN = np.logical_and(np.logical_not(gt), np.logical_not(pred)).sum()
    FN = np.logical_and(gt, np.logical_not(pred)).sum()
    FP = np.logical_and(np.logical_not(gt), pred).sum()
    return TP, TN, FP, FN

parser = argparse.ArgumentParser()
parser.add_argument("--dataset_name", type=str, default='yindaojing', 
                    help="path to the prediction results")
parser.add_argument("--pred_path", type=str, default=r'/root/lww/SAM2-UNet-main/BSSAM2UNet_test_45/', 
                    help="path to the prediction results")
parser.add_argument("--gt_path", type=str, default=r'/root/autodl-tmp/dataset/yindaojing/masks1',
                    help="path to the ground truth masks")
args = parser.parse_args()

sample_gray = dict(with_adaptive=True, with_dynamic=True)
sample_bin = dict(with_adaptive=False, with_dynamic=False, with_binary=True, sample_based=True)
overall_bin = dict(with_adaptive=False, with_dynamic=False, with_binary=True, sample_based=False)
FMv2 = py_sod_metrics.FmeasureV2(
    metric_handlers={  # 这个部分计算各种SOD评估指标
        "fm": py_sod_metrics.FmeasureHandler(**sample_gray, beta=0.3),
        "f1": py_sod_metrics.FmeasureHandler(**sample_gray, beta=1),
        "pre": py_sod_metrics.PrecisionHandler(**sample_gray),
        "rec": py_sod_metrics.RecallHandler(**sample_gray),
        "fpr": py_sod_metrics.FPRHandler(**sample_gray),
        "iou": py_sod_metrics.IOUHandler(**sample_gray),
        "dice": py_sod_metrics.DICEHandler(**sample_gray),
        "spec": py_sod_metrics.SpecificityHandler(**sample_gray),
        "ber": py_sod_metrics.BERHandler(**sample_gray),
        "oa": py_sod_metrics.OverallAccuracyHandler(**sample_gray),
        "kappa": py_sod_metrics.KappaHandler(**sample_gray),
        "sample_bifm": py_sod_metrics.FmeasureHandler(**sample_bin, beta=0.3),
        "sample_bif1": py_sod_metrics.FmeasureHandler(**sample_bin, beta=1),
        "sample_bipre": py_sod_metrics.PrecisionHandler(**sample_bin),
        "sample_birec": py_sod_metrics.RecallHandler(**sample_bin),
        "sample_bifpr": py_sod_metrics.FPRHandler(**sample_bin),
        "sample_biiou": py_sod_metrics.IOUHandler(**sample_bin),
        "sample_bidice": py_sod_metrics.DICEHandler(**sample_bin),
        "sample_bispec": py_sod_metrics.SpecificityHandler(**sample_bin),
        "sample_biber": py_sod_metrics.BERHandler(**sample_bin),
        "sample_bioa": py_sod_metrics.OverallAccuracyHandler(**sample_bin),
        "sample_bikappa": py_sod_metrics.KappaHandler(**sample_bin),
        "overall_bifm": py_sod_metrics.FmeasureHandler(**overall_bin, beta=0.3),
        "overall_bif1": py_sod_metrics.FmeasureHandler(**overall_bin, beta=1),
        "overall_bipre": py_sod_metrics.PrecisionHandler(**overall_bin),
        "overall_birec": py_sod_metrics.RecallHandler(**overall_bin),
        "overall_bifpr": py_sod_metrics.FPRHandler(**overall_bin),
        "overall_biiou": py_sod_metrics.IOUHandler(**overall_bin),
        "overall_bidice": py_sod_metrics.DICEHandler(**overall_bin),
        "overall_bispec": py_sod_metrics.SpecificityHandler(**overall_bin),
        "overall_biber": py_sod_metrics.BERHandler(**overall_bin),
        "overall_bioa": py_sod_metrics.OverallAccuracyHandler(**overall_bin),
        "overall_bikappa": py_sod_metrics.KappaHandler(**overall_bin),
    }
)

pred_root = args.pred_path
mask_root = args.gt_path
mask_name_list = sorted(os.listdir(mask_root))
for i, mask_name in enumerate(mask_name_list):
    print(f"[{i}] Processing {mask_name}...")
    mask_path = os.path.join(mask_root, mask_name)
    pred_path = os.path.join(pred_root, mask_name[:-4] + '.png')
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)

    mask_tensor = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float()  # 转换为torch tensor
    pred_tensor = torch.from_numpy(pred).unsqueeze(0).unsqueeze(0).float()

    FM.step(pred=pred, gt=mask)
    WFM.step(pred=pred, gt=mask)
    SM.step(pred=pred, gt=mask)
    EM.step(pred=pred, gt=mask)
    MAE.step(pred=pred, gt=mask)
    FMv2.step(pred=pred, gt=mask)
    # 调用calc_metrics计算各种指标
    _, _, ber, acc, precision, recall = calc_metrics(pred_tensor, mask_tensor)

fm = FM.get_results()["fm"]
wfm = WFM.get_results()["wfm"]
sm = SM.get_results()["sm"]
em = EM.get_results()["em"]
mae = MAE.get_results()["mae"]
fmv2 = FMv2.get_results()

curr_results = {
    "meandice": fmv2["dice"]["dynamic"].mean(),
    "meaniou": fmv2["iou"]["dynamic"].mean(),
    'Smeasure': sm,
    "wFmeasure": wfm,  # For Marine Animal Segmentation
    "adpFm": fm["adp"], # For Camouflaged Object Detection
    "meanEm": em["curve"].mean(),
    "MAE": mae,
    "BER": ber,  # 获取 BER 的平均值
    "Accuracy": acc,  # 获取 Accuracy
    "Precision": precision,  # 获取 Precision
    "Recall": recall,  # 获取 Recall
}

print(args.dataset_name)
print("mDice: ", curr_results["meandice"])
print("mIoU: ", curr_results["meaniou"])
print("S-measure: ", curr_results["Smeasure"])
print("Weighted F-measure: ", curr_results["wFmeasure"])
print("Adapted F-measure: ", curr_results["adpFm"])
print("Mean E-measure: ", curr_results["meanEm"])
print("MAE: ", curr_results["MAE"])
print("BER: ", curr_results["BER"])
print("Accuracy: ", curr_results["Accuracy"])
print("Precision: ", curr_results["Precision"])
print("Recall: ", curr_results["Recall"])
