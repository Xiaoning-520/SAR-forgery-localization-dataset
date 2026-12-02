#新代码，为msar数据集，但未跑

import argparse
import csv
import json
import math
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from sar_multibranch_net import SARMultiBranchTamperNet


# ==================== 配置（修改此处即可） ====================
DATA_ROOT = "/home/liuxn/workspace/20260421paper/AIR&MSAR"
DATASET = "MSAR"  # AIRCRAFT | MSAR

TRAIN_SPLIT = "train"
VAL_SPLIT = "val"
INPUT_SIZE = 256
IN_CHANNELS = 3  # 1: 灰度输入；3: RGB 输入
BASE_CHANNELS = 24
NSWT_LEVELS = 2
BATCH_SIZE = 8
VAL_BATCH_SIZE = 8
EPOCHS = 200
LR = 2e-4
WEIGHT_DECAY = 1e-4
MAX_POS_WEIGHT = 10.0
AUX64_WEIGHT = 0.20
AUX128_WEIGHT = 0.15
BRANCH_WEIGHT = 0.05
GRAD_CLIP = 1.0
NUM_WORKERS = 8
SEED = 42
THRESHOLD_STEP = 0.05
SAVE_DIR = f"results2/my_model_fair_{DATASET}"
SAVE_VAL_VIS = True
NUM_VAL_VIS = 6
LOG_EVERY = 20
RESUME = ""
# ============================================================== 


VALID_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
REAL_ZERO_MASK = "__REAL_ZERO_MASK__"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def estimate_mean_std(pairs: List[Tuple[str, str]], in_channels: int) -> Tuple[List[float], List[float]]:
    """Compute normalization statistics from training images only."""
    channel_sum = np.zeros(in_channels, dtype=np.float64)
    channel_sq_sum = np.zeros(in_channels, dtype=np.float64)
    pixel_count = 0
    flag = cv2.IMREAD_GRAYSCALE if in_channels == 1 else cv2.IMREAD_COLOR
    for image_path, _ in tqdm(pairs, desc="EstimateMeanStd", leave=True):
        image = cv2.imread(image_path, flag)
        if image is None:
            raise RuntimeError(f"读取失败: {image_path}")
        if in_channels == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if in_channels == 1:
            image = image[..., None]
        image = image.astype(np.float64) / 255.0
        channel_sum += image.sum(axis=(0, 1))
        channel_sq_sum += np.square(image).sum(axis=(0, 1))
        pixel_count += image.shape[0] * image.shape[1]
    mean = channel_sum / pixel_count
    std = np.sqrt(np.maximum(channel_sq_sum / pixel_count - np.square(mean), 1e-12))
    return mean.tolist(), std.tolist()


def collect_inpaint_split_pairs(dataset_root: str, split: str) -> List[Tuple[str, str]]:
    split_root = os.path.join(dataset_root, split)
    if not os.path.isdir(split_root):
        raise FileNotFoundError(f"缺少 split 目录: {split_root}")

    pairs: List[Tuple[str, str]] = []
    real_dir = os.path.join(split_root, "real")
    if not os.path.isdir(real_dir):
        raise FileNotFoundError(f"缺少 real 目录: {real_dir}")
    for name in sorted(os.listdir(real_dir)):
        stem, ext = os.path.splitext(name)
        if ext.lower() in VALID_EXTS:
            pairs.append((os.path.join(real_dir, name), REAL_ZERO_MASK))

    mask_dir = os.path.join(split_root, "inpaint_mask")
    if not os.path.isdir(mask_dir):
        raise FileNotFoundError(f"缺少 inpaint_mask 目录: {mask_dir}")
    mask_map = {}
    for name in os.listdir(mask_dir):
        stem, ext = os.path.splitext(name)
        if ext.lower() in VALID_EXTS:
            mask_map[stem] = name

    for subdir in ("Lama", "ZITS"):
        img_dir = os.path.join(split_root, subdir)
        if not os.path.isdir(img_dir):
            raise FileNotFoundError(f"缺少 {subdir} 目录: {img_dir}")
        img_map = {}
        for name in os.listdir(img_dir):
            stem, ext = os.path.splitext(name)
            if ext.lower() in VALID_EXTS:
                img_map[stem] = name
        stems = sorted(set(img_map.keys()) & set(mask_map.keys()))
        if not stems:
            raise RuntimeError(f"{img_dir} 与 {mask_dir} 未找到可配对样本")
        for stem in stems:
            pairs.append((os.path.join(img_dir, img_map[stem]), os.path.join(mask_dir, mask_map[stem])))

    if not pairs:
        raise RuntimeError(f"{split_root} 下未找到任何样本")
    return pairs


class FairInpaintDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str]], input_size: int, in_channels: int, mean, std, train: bool):
        self.pairs = pairs
        self.input_size = input_size
        self.in_channels = in_channels
        self.train = train
        self.mean = np.asarray(mean, dtype=np.float32).reshape(1, 1, in_channels)
        self.std = np.asarray(std, dtype=np.float32).reshape(1, 1, in_channels)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        img_path, mask_path = self.pairs[idx]
        flag = cv2.IMREAD_GRAYSCALE if self.in_channels == 1 else cv2.IMREAD_COLOR
        img = cv2.imread(img_path, flag)
        if img is None:
            raise RuntimeError(f"读取失败: {img_path} / {mask_path}")

        if mask_path == REAL_ZERO_MASK:
            mask = np.zeros(img.shape[:2], dtype=np.uint8)
        else:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise RuntimeError(f"读取失败: {img_path} / {mask_path}")
        if img.shape[:2] != mask.shape[:2]:
            raise RuntimeError(f"Image/mask size mismatch: {img_path} / {mask_path}")
        if img.shape[:2] != (self.input_size, self.input_size):
            raise RuntimeError(f"Expected {self.input_size}x{self.input_size}, got {img.shape[:2]}: {img_path}")
        if self.in_channels == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.train:
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
                mask = np.ascontiguousarray(mask[:, ::-1])
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[::-1, :])
                mask = np.ascontiguousarray(mask[::-1, :])
            if random.random() < 0.5:
                k = random.randrange(4)
                if k:
                    img = np.rot90(img, k).copy()
                    mask = np.rot90(mask, k).copy()

        if self.in_channels == 1:
            img = img[..., None]
        img = img.astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        mask = (mask.astype(np.float32) > 127.5).astype(np.float32)

        img_t = torch.from_numpy(img.transpose(2, 0, 1)).float()
        mask_t = torch.from_numpy(mask).unsqueeze(0).float()
        return img_t, mask_t


@dataclass
class Meter:
    tp: float = 0.0
    fp: float = 0.0
    fn: float = 0.0
    tn: float = 0.0
    prob_sum: float = 0.0
    pred_sum: float = 0.0
    gt_sum: float = 0.0
    pixel_count: float = 0.0
    image_f1: List[float] = None
    image_iou: List[float] = None

    def __post_init__(self):
        self.image_f1 = []
        self.image_iou = []

    def update(self, pred_bin: np.ndarray, gt_bin: np.ndarray, prob: np.ndarray = None) -> None:
        self.tp += float(np.sum(pred_bin * gt_bin))
        self.fp += float(np.sum(pred_bin * (1.0 - gt_bin)))
        self.fn += float(np.sum((1.0 - pred_bin) * gt_bin))
        self.tn += float(np.sum((1.0 - pred_bin) * (1.0 - gt_bin)))
        self.pred_sum += float(np.sum(pred_bin))
        self.gt_sum += float(np.sum(gt_bin))
        self.pixel_count += float(gt_bin.size)
        if prob is not None:
            self.prob_sum += float(np.sum(prob))
        for pred, gt in zip(pred_bin, gt_bin):
            image_tp = float(np.sum(pred * gt))
            image_fp = float(np.sum(pred * (1.0 - gt)))
            image_fn = float(np.sum((1.0 - pred) * gt))
            image_precision = image_tp / (image_tp + image_fp + 1e-8)
            image_recall = image_tp / (image_tp + image_fn + 1e-8)
            self.image_f1.append(2.0 * image_precision * image_recall / (image_precision + image_recall + 1e-8))
            self.image_iou.append(image_tp / (image_tp + image_fp + image_fn + 1e-8))

    def compute(self, eps: float = 1e-8) -> Dict[str, float]:
        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        iou = self.tp / (self.tp + self.fp + self.fn + eps)
        oa = (self.tp + self.tn) / (self.tp + self.tn + self.fp + self.fn + eps)
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": iou,
            "macro_f1": float(np.mean(self.image_f1)) if self.image_f1 else 0.0,
            "macro_iou": float(np.mean(self.image_iou)) if self.image_iou else 0.0,
            "oa": oa,
            "pred_fg": self.pred_sum / (self.pixel_count + eps),
            "gt_fg": self.gt_sum / (self.pixel_count + eps),
            "prob_mean": self.prob_sum / (self.pixel_count + eps),
        }


class DiceLoss(nn.Module):
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits).flatten(1)
        targets = targets.flatten(1)
        inter = (probs * targets).sum(1)
        dice = (2.0 * inter + 1.0) / (probs.sum(1) + targets.sum(1) + 1.0)
        return 1.0 - dice.mean()


class SegmentationLoss(nn.Module):
    def __init__(self, pos_weight: float):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor([pos_weight], dtype=torch.float32))
        self.dice = DiceLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=self.pos_weight)
        dice = self.dice(logits, targets)
        return 0.5 * bce + 0.5 * dice


def estimate_pos_weight(pairs: List[Tuple[str, str]], input_size: int, max_weight: float) -> float:
    positive = 0
    total = 0
    for _, mask_path in tqdm(pairs, desc="EstimatePosWeight", leave=True):
        if mask_path == REAL_ZERO_MASK:
            total += input_size * input_size
            continue
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"读取失败: {mask_path}")
        positive += int((mask > 127).sum())
        total += int(mask.size)
    if positive <= 0:
        raise RuntimeError("训练掩码中没有正样本，请检查 inpaint_mask。")
    return float(np.clip((total - positive) / positive, 1.0, max_weight))


def accuracy_from_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pred = (torch.sigmoid(logits) >= 0.5).float()
    return (pred == (mask > 0.5).float()).float().mean()


def loss_from_outputs(outputs, target, criterion, args):
    losses = {"main": criterion(outputs["logits"], target)}
    losses["aux_64"] = criterion(outputs["aux_64"], target)
    losses["aux_128"] = criterion(outputs["aux_128"], target)
    losses["spatial_branch"] = criterion(outputs["spatial_branch"], target)
    losses["frequency_branch"] = criterion(outputs["frequency_branch"], target)
    total = (
        losses["main"]
        + args.aux64_weight * losses["aux_64"]
        + args.aux128_weight * losses["aux_128"]
        + args.branch_weight * (losses["spatial_branch"] + losses["frequency_branch"])
    )
    return total, losses


def tensor_norm_to_u8(img_chw: torch.Tensor, in_channels: int, mean, std) -> np.ndarray:
    img = img_chw.detach().cpu().numpy().transpose(1, 2, 0)
    mean = np.asarray(mean, dtype=np.float32).reshape(1, 1, in_channels)
    std = np.asarray(std, dtype=np.float32).reshape(1, 1, in_channels)
    img = np.clip(img * std + mean, 0.0, 1.0)
    if in_channels == 1:
        gray = (img[..., 0] * 255.0).astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return (img * 255.0).astype(np.uint8)


def save_val_triplet(img, gt, prob, save_path: str, args) -> None:
    img_u8 = tensor_norm_to_u8(img, args.in_channels, args.mean, args.std)
    gt_u8 = (gt.squeeze(0).detach().cpu().numpy() > 0.5).astype(np.uint8) * 255
    prob_u8 = (np.clip(prob.squeeze(0).detach().cpu().numpy(), 0.0, 1.0) * 255.0).astype(np.uint8)
    panel = np.concatenate([img_u8, cv2.cvtColor(gt_u8, cv2.COLOR_GRAY2RGB), cv2.cvtColor(prob_u8, cv2.COLOR_GRAY2RGB)], axis=1)
    cv2.imwrite(save_path, cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))


def strip_module_prefix(state_dict):
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k.replace("module.", "", 1): v for k, v in state_dict.items()}


def parse_args():
    dataset_root = os.path.join(DATA_ROOT, DATASET)
    p = argparse.ArgumentParser("My model fair train (AIR&MSAR inpaint split)")
    p.add_argument("--data_root", default=DATA_ROOT, type=str)
    p.add_argument("--dataset", default=DATASET, choices=["AIRCRAFT", "MSAR"])
    p.add_argument("--dataset_root", default=dataset_root, type=str)
    p.add_argument("--train_split", default=TRAIN_SPLIT, type=str)
    p.add_argument("--val_split", default=VAL_SPLIT, type=str)
    p.add_argument("--input_size", default=INPUT_SIZE, type=int)
    p.add_argument("--in_channels", default=IN_CHANNELS, type=int, choices=[1, 3])
    p.add_argument("--base_channels", default=BASE_CHANNELS, type=int)
    p.add_argument("--nswt_levels", default=NSWT_LEVELS, type=int)
    p.add_argument("--epochs", default=EPOCHS, type=int)
    p.add_argument("--batch_size", default=BATCH_SIZE, type=int)
    p.add_argument("--val_batch_size", default=VAL_BATCH_SIZE, type=int)
    p.add_argument("--num_workers", default=NUM_WORKERS, type=int)
    p.add_argument("--lr", default=LR, type=float)
    p.add_argument("--weight_decay", default=WEIGHT_DECAY, type=float)
    p.add_argument("--max_pos_weight", default=MAX_POS_WEIGHT, type=float)
    p.add_argument("--aux64_weight", default=AUX64_WEIGHT, type=float)
    p.add_argument("--aux128_weight", default=AUX128_WEIGHT, type=float)
    p.add_argument("--branch_weight", default=BRANCH_WEIGHT, type=float)
    p.add_argument("--grad_clip", default=GRAD_CLIP, type=float)
    p.add_argument("--threshold_step", default=THRESHOLD_STEP, type=float)
    p.add_argument("--save_dir", default=SAVE_DIR, type=str)
    p.add_argument("--seed", default=SEED, type=int)
    p.add_argument("--resume", default=RESUME, type=str)
    p.add_argument("--log_every", default=LOG_EVERY, type=int)
    p.add_argument("--num_val_vis", default=NUM_VAL_VIS, type=int)
    p.add_argument("--mean", nargs="+", type=float, default=None)
    p.add_argument("--std", nargs="+", type=float, default=None)
    args = p.parse_args()
    if args.dataset_root == dataset_root:
        args.dataset_root = os.path.join(args.data_root, args.dataset)
    if args.save_dir == SAVE_DIR:
        args.save_dir = f"results/my_model_fair_{args.dataset}"
    if (args.mean is None) != (args.std is None):
        raise ValueError("--mean and --std must be supplied together")
    if args.mean is not None and (len(args.mean) != args.in_channels or len(args.std) != args.in_channels):
        raise ValueError("--mean 和 --std 的长度必须等于 --in_channels")
    args.save_val_vis = SAVE_VAL_VIS
    return args


def train_one_epoch(model, loader, optimizer, criterion, device, args):
    model.train()
    losses = []
    accs = []
    pbar = tqdm(enumerate(loader, 1), total=len(loader), desc="Train", leave=True)
    for step, (imgs, masks) in pbar:
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        outputs = model(imgs)
        logits = outputs["logits"]
        if logits.shape[-2:] != masks.shape[-2:]:
            for key in outputs:
                outputs[key] = F.interpolate(outputs[key], size=masks.shape[-2:], mode="bilinear", align_corners=False)
            logits = outputs["logits"]
        loss, _ = loss_from_outputs(outputs, masks, criterion, args)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        li = float(loss.item())
        ai = float(accuracy_from_logits(logits.detach(), masks).cpu().item())
        losses.append(li)
        accs.append(ai)
        if args.log_every > 0 and (step % args.log_every == 0 or step == len(loader)):
            pbar.set_postfix({"loss": f"{li:.4f}", "acc": f"{ai:.4f}", "avg": f"{np.mean(losses):.4f}"})
    return float(np.mean(losses)) if losses else 0.0, float(np.mean(accs)) if accs else 0.0


@torch.no_grad()
def evaluate(model, loader, device, args, thresholds, *, epoch: int = 0, vis_root: str = ""):
    model.eval()
    meters = {threshold: Meter() for threshold in thresholds}
    vis_saved = 0
    if args.save_val_vis:
        ensure_dir(vis_root)
    for imgs, masks in tqdm(loader, desc="Val", leave=True):
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = model(imgs)["logits"]
        if logits.shape[-2:] != masks.shape[-2:]:
            logits = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
        prob = torch.sigmoid(logits)
        gt_bin = (masks > 0.5).float()
        for threshold, meter in meters.items():
            meter.update((prob >= threshold).float().cpu().numpy(), gt_bin.cpu().numpy(), prob.cpu().numpy())
        if args.save_val_vis and vis_saved < args.num_val_vis:
            save_path = os.path.join(vis_root, f"epoch_{epoch:03d}_sample_{vis_saved:02d}.png")
            save_val_triplet(imgs[0], masks[0], prob[0].detach().cpu(), save_path, args)
            vis_saved += 1
    return {threshold: meter.compute() for threshold, meter in meters.items()}


def main():
    args = parse_args()
    set_seed(args.seed)
    ensure_dir(args.save_dir)
    weights_dir = os.path.join(args.save_dir, "weights")
    ensure_dir(weights_dir)
    val_vis_root = os.path.join(args.save_dir, "val_vis")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_pairs = collect_inpaint_split_pairs(args.dataset_root, args.train_split)
    val_pairs = collect_inpaint_split_pairs(args.dataset_root, args.val_split)
    if args.mean is None:
        args.mean, args.std = estimate_mean_std(train_pairs, args.in_channels)
        print(f"[Normalize] training-set mean={args.mean}, std={args.std}")
    print(
        f"[Config] dataset={args.dataset_root} train={len(train_pairs)} ({args.train_split}) "
        f"val={len(val_pairs)} ({args.val_split}) epochs={args.epochs} batch={args.batch_size} "
        f"val_batch={args.val_batch_size} lr={args.lr} input={args.input_size} channels={args.in_channels} "
        f"save_dir={args.save_dir} [real + Lama + ZITS]"
    )

    train_ds = FairInpaintDataset(train_pairs, args.input_size, args.in_channels, args.mean, args.std, train=True)
    val_ds = FairInpaintDataset(val_pairs, args.input_size, args.in_channels, args.mean, args.std, train=False)
    pin = device.type == "cuda"
    persistent_workers = args.num_workers > 0
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin, drop_last=False, persistent_workers=persistent_workers)
    val_loader = DataLoader(val_ds, batch_size=args.val_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin, persistent_workers=persistent_workers)

    pos_weight = estimate_pos_weight(train_pairs, args.input_size, args.max_pos_weight)
    print(f"[Loss] pos_weight={pos_weight:.4f}")
    model = SARMultiBranchTamperNet(args.in_channels, args.base_channels, args.nswt_levels, return_logits=True, return_aux=True).to(device)
    criterion = SegmentationLoss(pos_weight).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", patience=5, factor=0.5)

    start_epoch = 1
    best_score = -1.0
    best_epoch = 0
    best_threshold = 0.5
    history = []
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(strip_module_prefix(state), strict=True)
        if isinstance(ckpt, dict) and "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_score = float(ckpt.get("best_score", ckpt.get("best_acc", -1.0)))
            best_epoch = int(ckpt.get("best_epoch", 0))
            best_threshold = float(ckpt.get("threshold", best_threshold))
            history = ckpt.get("history", [])

    csv_path = os.path.join(args.save_dir, "train_log.csv")
    if os.path.isfile(csv_path) and not args.resume:
        os.remove(csv_path)

    if not 0.0 < args.threshold_step < 1.0:
        raise ValueError("--threshold_step must lie in (0, 1)")
    thresholds = [round(float(t), 4) for t in np.arange(args.threshold_step, 1.0, args.threshold_step)]
    for epoch in range(start_epoch, args.epochs + 1):
        print(f"=== Epoch {epoch}/{args.epochs}: Train ===", flush=True)
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, args)
        print(f"=== Epoch {epoch}/{args.epochs}: Val ===", flush=True)
        metrics_by_threshold = evaluate(model, val_loader, device, args, thresholds, epoch=epoch, vis_root=val_vis_root)
        selected_threshold, val_metrics = max(metrics_by_threshold.items(), key=lambda item: item[1]["macro_f1"])
        val_acc = val_metrics["oa"]
        val_score = val_metrics["macro_f1"]
        scheduler.step(val_score)

        row = {
            "epoch": epoch,
            "train_acc": train_acc,
            "train_loss": train_loss,
            "val_acc": val_acc,
            "val_metrics": val_metrics,
            "val_score": val_score,
            "threshold": selected_threshold,
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        print(
            f"[Epoch {epoch:03d}] trainAcc={train_acc * 100:.4f}% loss={train_loss:.6f} "
            f"valAcc={val_acc * 100:.4f}% | P={val_metrics['precision']:.4f} R={val_metrics['recall']:.4f} "
            f"microF1={val_metrics['f1']:.4f} microIoU={val_metrics['iou']:.4f} macroF1={val_metrics['macro_f1']:.4f} macroIoU={val_metrics['macro_iou']:.4f} OA={val_metrics['oa']:.4f} "
            f"predFg={val_metrics['pred_fg']:.6f} gtFg={val_metrics['gt_fg']:.6f} probMean={val_metrics['prob_mean']:.6f} "
            f"threshold={selected_threshold:.2f} lr={row['lr']:.3e}"
        )

        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_score": best_score,
            "best_epoch": best_epoch,
            "threshold": selected_threshold,
            "history": history,
            "args": vars(args),
        }
        if best_score < val_score:
            best_score = val_score
            best_epoch = epoch
            best_threshold = selected_threshold
            checkpoint["best_score"] = best_score
            checkpoint["best_epoch"] = best_epoch
            torch.save(checkpoint, os.path.join(args.save_dir, "best.pth"))
            torch.save(model.state_dict(), os.path.join(weights_dir, f"weights_{best_epoch}.pth"))
            torch.save(model.state_dict(), os.path.join(weights_dir, "best_weights.pth"))
            print(f"==>> new best valScore={best_score:.6f} @ epoch {best_epoch}")

        checkpoint["best_score"] = best_score
        checkpoint["best_epoch"] = best_epoch
        torch.save(checkpoint, os.path.join(args.save_dir, "last.pth"))
        torch.save(model.state_dict(), os.path.join(weights_dir, "weights_last.pth"))

        with open(os.path.join(args.save_dir, "train_log.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "epoch", "train_acc", "train_loss", "val_acc", "val_precision", "val_recall", "val_f1",
                    "val_iou", "val_macro_f1", "val_macro_iou", "val_oa", "val_pred_fg", "val_gt_fg", "val_prob_mean", "val_score", "threshold", "lr",
                ],
            )
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow({
                "epoch": epoch,
                "train_acc": train_acc,
                "train_loss": train_loss,
                "val_acc": val_acc,
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1"],
                "val_iou": val_metrics["iou"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_macro_iou": val_metrics["macro_iou"],
                "val_oa": val_metrics["oa"],
                "val_pred_fg": val_metrics["pred_fg"],
                "val_gt_fg": val_metrics["gt_fg"],
                "val_prob_mean": val_metrics["prob_mean"],
                "val_score": val_score,
                "threshold": selected_threshold,
                "lr": row["lr"],
            })

    with open(os.path.join(args.save_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"bestScore": best_score, "best_epoch": best_epoch, "threshold": best_threshold}, f, indent=2, ensure_ascii=False)
    print(f"Training finished. bestScore={best_score:.6f} @ epoch {best_epoch}")


if __name__ == "__main__":
    main()
