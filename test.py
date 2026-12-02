import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from sar_multibranch_net import SARMultiBranchTamperNet

# # 1.AIR测试,最佳
# # ==================== 配置（修改此处即可） ====================
# DATA_ROOT = "/home/liuxn/workspace/20260421paper/AIR&MSAR"
# DATASET = "AIRCRAFT"  # AIRCRAFT | MSAR

# TEST_SPLIT = "test"
# INPUT_SIZE = 256
# IN_CHANNELS = 3  # 必须与 train_my_model_air.py 的训练配置一致
# BASE_CHANNELS = 24
# NSWT_LEVELS = 2
# THRESHOLD = 0.5
# BATCH_SIZE = 1
# NUM_WORKERS = 8
# TRAIN_SAVE_DIR = f"results/my_model_fair_{DATASET}"
# SAVE_DIR = f"{TRAIN_SAVE_DIR}/test_best"
# CKPT = r"/home/liuxn/workspace/SAR_MULITI/results/my_model_fair_AIRCRAFT/best.pth"  # 留空则自动读取 TRAIN_SAVE_DIR/best.pth 或 weights/best_weights.pth
# #============================================================== 

# #AIR测试，最后
# # ==================== 配置（修改此处即可） ====================
# DATA_ROOT = "/home/liuxn/workspace/20260421paper/AIR&MSAR"
# DATASET = "AIRCRAFT"  # AIRCRAFT | MSAR

# TEST_SPLIT = "test"
# INPUT_SIZE = 256
# IN_CHANNELS = 3  # 必须与 train_my_model_air.py 的训练配置一致
# BASE_CHANNELS = 24
# NSWT_LEVELS = 2
# THRESHOLD = 0.5
# BATCH_SIZE = 1
# NUM_WORKERS = 8
# TRAIN_SAVE_DIR = f"results/my_model_fair_{DATASET}"
# SAVE_DIR = f"{TRAIN_SAVE_DIR}/test_last"
# CKPT = r"/home/liuxn/workspace/SAR_MULITI/results/my_model_fair_AIRCRAFT/last.pth"  # 留空则自动读取 TRAIN_SAVE_DIR/best.pth 或 weights/best_weights.pth
# # # ============================================================== 


# #MSAR测试，最佳
# # ==================== 配置（修改此处即可） ====================
# DATA_ROOT = "/home/liuxn/workspace/20260421paper/AIR&MSAR"
# DATASET = "MSAR"  # AIRCRAFT | MSAR

# TEST_SPLIT = "test"
# INPUT_SIZE = 256
# IN_CHANNELS = 3  # 必须与 train_my_model_air.py 的训练配置一致
# BASE_CHANNELS = 24
# NSWT_LEVELS = 2
# THRESHOLD = 0.5
# BATCH_SIZE = 1
# NUM_WORKERS = 8
# TRAIN_SAVE_DIR = f"results/my_model_fair_{DATASET}"
# SAVE_DIR = f"{TRAIN_SAVE_DIR}/test_best"
# CKPT = r"/home/liuxn/workspace/SAR_MULITI/results/my_model_fair_MSAR/best.pth"  # 留空则自动读取 TRAIN_SAVE_DIR/best.pth 或 weights/best_weights.pth
# # # ============================================================== 



#MSAR测试，最后
# ==================== 配置（修改此处即可） ====================
DATA_ROOT = "/home/liuxn/workspace/20260421paper/AIR&MSAR"
DATASET = "MSAR"  # AIRCRAFT | MSAR

TEST_SPLIT = "test"
INPUT_SIZE = 256
IN_CHANNELS = 3  # 必须与 train_my_model_air.py 的训练配置一致
BASE_CHANNELS = 24
NSWT_LEVELS = 2
THRESHOLD = 0.5
BATCH_SIZE = 1
NUM_WORKERS = 8
TRAIN_SAVE_DIR = f"results/my_model_fair_{DATASET}"
SAVE_DIR = f"{TRAIN_SAVE_DIR}/test_last"
CKPT = r"/home/liuxn/workspace/SAR_MULITI/results/my_model_fair_MSAR/last.pth"  # 留空则自动读取 TRAIN_SAVE_DIR/best.pth 或 weights/best_weights.pth
# # ============================================================== 


VALID_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
REAL_ZERO_MASK = "__REAL_ZERO_MASK__"


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def default_mean_std(in_channels: int):
    if in_channels == 1:
        return [0.5], [0.5]
    return [0.485, 0.430, 0.387], [0.239, 0.225, 0.230]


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


class FairEvalDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str]], input_size: int, in_channels: int, mean, std):
        self.pairs = pairs
        self.input_size = input_size
        self.in_channels = in_channels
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
        if self.in_channels == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if mask_path == REAL_ZERO_MASK:
            mask = np.zeros(img.shape[:2], dtype=np.uint8)
        else:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise RuntimeError(f"读取失败: {img_path} / {mask_path}")
        if img.shape[:2] != mask.shape[:2]:
            raise RuntimeError(f"Image/mask size mismatch: {img_path} / {mask_path}")
        if img.shape[:2] != (self.input_size, self.input_size):
            raise RuntimeError(
                f"Expected {self.input_size}x{self.input_size}, got {img.shape[:2]}: {img_path}"
            )

        if self.in_channels == 1:
            img = img[..., None]
        img = img.astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        mask = (mask.astype(np.float32) > 127.5).astype(np.float32)

        stem = os.path.splitext(os.path.basename(img_path))[0]
        parent = os.path.basename(os.path.dirname(img_path))
        if parent == "real":
            stem = f"real_{stem}"
        else:
            stem = f"{parent}_{stem}"
        return torch.from_numpy(img.transpose(2, 0, 1)).float(), torch.from_numpy(mask).unsqueeze(0).float(), stem


@dataclass
class Meter:
    tp: float = 0.0
    fp: float = 0.0
    fn: float = 0.0
    tn: float = 0.0
    pred_sum: float = 0.0
    gt_sum: float = 0.0
    prob_sum: float = 0.0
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
        # 与 train_my_model_air.py 的验证逻辑一致：先逐图计算，再求宏平均。
        for pred, gt in zip(pred_bin, gt_bin):
            image_tp = float(np.sum(pred * gt))
            image_fp = float(np.sum(pred * (1.0 - gt)))
            image_fn = float(np.sum((1.0 - pred) * gt))
            image_precision = image_tp / (image_tp + image_fp + 1e-8)
            image_recall = image_tp / (image_tp + image_fn + 1e-8)
            self.image_f1.append(
                2.0 * image_precision * image_recall / (image_precision + image_recall + 1e-8)
            )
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


def strip_module_prefix(state_dict):
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k.replace("module.", "", 1): v for k, v in state_dict.items()}


def resolve_ckpt(ckpt: str, train_save_dir: str) -> str:
    if ckpt:
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(f"权重文件不存在: {ckpt}")
        return ckpt
    for candidate in (
        os.path.join(train_save_dir, "best.pth"),
        os.path.join(train_save_dir, "weights", "best_weights.pth"),
        os.path.join(train_save_dir, "last.pth"),
        os.path.join(train_save_dir, "weights", "weights_last.pth"),
    ):
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(f"未找到可用权重，请设置 CKPT 或先完成训练: {train_save_dir}")


def load_training_metadata(ckpt_path: str, train_save_dir: str):
    """从 checkpoint 或训练目录恢复归一化参数和训练阶段选出的阈值。"""
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    metadata = checkpoint if isinstance(checkpoint, dict) else {}
    saved_args = metadata.get("args", {}) if isinstance(metadata.get("args", {}), dict) else {}

    summary_path = os.path.join(train_save_dir, "summary.json")
    summary = {}
    if os.path.isfile(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)

    mean = saved_args.get("mean")
    std = saved_args.get("std")
    if mean is None or std is None:
        # 纯 state_dict 权重没有训练参数，从同一目录的 checkpoint 读取。
        for candidate in (
            os.path.join(train_save_dir, "last.pth"),
            os.path.join(train_save_dir, "best.pth"),
        ):
            if os.path.isfile(candidate):
                candidate_ckpt = torch.load(candidate, map_location="cpu")
                candidate_args = candidate_ckpt.get("args", {}) if isinstance(candidate_ckpt, dict) else {}
                if isinstance(candidate_args, dict) and candidate_args.get("mean") is not None:
                    mean = candidate_args.get("mean")
                    std = candidate_args.get("std")
                    break

    threshold = metadata.get("threshold")
    if threshold is None:
        threshold = summary.get("threshold")
    return checkpoint, mean, std, threshold

def parse_args():
    dataset_root = os.path.join(DATA_ROOT, DATASET)
    p = argparse.ArgumentParser("My model fair test (AIR&MSAR inpaint split)")
    p.add_argument("--data_root", default=DATA_ROOT, type=str)
    p.add_argument("--dataset", default=DATASET, choices=["AIRCRAFT", "MSAR"])
    p.add_argument("--dataset_root", default=dataset_root, type=str)
    p.add_argument("--test_split", default=TEST_SPLIT, type=str)
    p.add_argument("--ckpt", default=CKPT, type=str)
    p.add_argument("--input_size", default=INPUT_SIZE, type=int)
    p.add_argument("--in_channels", default=IN_CHANNELS, type=int, choices=[1, 3])
    p.add_argument("--base_channels", default=BASE_CHANNELS, type=int)
    p.add_argument("--nswt_levels", default=NSWT_LEVELS, type=int)
    p.add_argument("--threshold", default=THRESHOLD, type=float)
    p.add_argument("--batch_size", default=BATCH_SIZE, type=int)
    p.add_argument("--num_workers", default=NUM_WORKERS, type=int)
    p.add_argument("--train_save_dir", default=TRAIN_SAVE_DIR, type=str)
    p.add_argument("--save_dir", default=SAVE_DIR, type=str)
    p.add_argument("--mean", nargs="+", type=float, default=None)
    p.add_argument("--std", nargs="+", type=float, default=None)
    args = p.parse_args()
    if args.dataset_root == dataset_root:
        args.dataset_root = os.path.join(args.data_root, args.dataset)
    if args.train_save_dir == TRAIN_SAVE_DIR:
        args.train_save_dir = f"results/my_model_fair_{args.dataset}"
    return args


@torch.no_grad()
def main():
    args = parse_args()
    ckpt_path = resolve_ckpt(args.ckpt, args.train_save_dir)
    ckpt, saved_mean, saved_std, saved_threshold = load_training_metadata(
        ckpt_path, args.train_save_dir
    )
    saved_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if isinstance(saved_args, dict):
        for key in ("input_size", "in_channels", "base_channels", "nswt_levels"):
            if key in saved_args:
                setattr(args, key, saved_args[key])
    if args.mean is None and args.std is None:
        args.mean, args.std = saved_mean, saved_std
    if args.mean is None or args.std is None:
        args.mean, args.std = default_mean_std(args.in_channels)
    if args.threshold == THRESHOLD and saved_threshold is not None:
        args.threshold = float(saved_threshold)

    print(
        f"[Config] dataset={args.dataset_root} test={args.test_split} ckpt={ckpt_path} "
        f"threshold={args.threshold} channels={args.in_channels} save_dir={args.save_dir}"
    )
    ensure_dir(args.save_dir)
    save_prob_dir = os.path.join(args.save_dir, "pred_prob")
    save_bin_dir = os.path.join(args.save_dir, "pred_bin")
    ensure_dir(save_prob_dir)
    ensure_dir(save_bin_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = collect_inpaint_split_pairs(args.dataset_root, args.test_split)
    print(f"Test dataset: {args.dataset_root}/{args.test_split} | samples={len(pairs)}")
    ds = FairEvalDataset(pairs, args.input_size, args.in_channels, args.mean, args.std)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")

    model = SARMultiBranchTamperNet(args.in_channels, args.base_channels, args.nswt_levels, return_logits=True, return_aux=False).to(device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(strip_module_prefix(state), strict=True)
    model.eval()
    print(f"==>> loaded ckpt: {ckpt_path}")

    meter = Meter()
    for imgs, gts, stems in tqdm(loader, desc="Test", leave=True):
        imgs = imgs.to(device, non_blocking=True)
        gts = gts.to(device, non_blocking=True)
        logits = model(imgs)
        if logits.shape[-2:] != gts.shape[-2:]:
            logits = F.interpolate(logits, size=gts.shape[-2:], mode="bilinear", align_corners=False)
        probs = torch.sigmoid(logits).cpu().numpy()
        gts_np = gts.cpu().numpy()
        pred_bin = (probs >= args.threshold).astype(np.float32)
        gt_bin = (gts_np > 0.5).astype(np.float32)
        meter.update(pred_bin, gt_bin, probs)

        for i in range(probs.shape[0]):
            prob_u8 = np.clip(probs[i, 0] * 255.0, 0, 255).astype(np.uint8)
            bin_u8 = (pred_bin[i, 0] * 255.0).astype(np.uint8)
            cv2.imwrite(os.path.join(save_prob_dir, stems[i] + ".png"), prob_u8)
            cv2.imwrite(os.path.join(save_bin_dir, stems[i] + ".png"), bin_u8)

    metrics = meter.compute()
    print(
        "Test metrics => "
        f"Precision: {metrics['precision']:.4f} Recall: {metrics['recall']:.4f} "
        f"microF1: {metrics['f1']:.4f} microIoU: {metrics['iou']:.4f} "
        f"macroF1: {metrics['macro_f1']:.4f} macroIoU: {metrics['macro_iou']:.4f} "
        f"OA: {metrics['oa']:.4f} "
        f"predFg: {metrics['pred_fg']:.6f} gtFg: {metrics['gt_fg']:.6f} probMean: {metrics['prob_mean']:.6f}"
    )
    result = {
        "dataset_root": args.dataset_root,
        "test_split": args.test_split,
        "ckpt": ckpt_path,
        "threshold": args.threshold,
        "num_images": len(pairs),
        "metrics": metrics,
    }
    with open(os.path.join(args.save_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"==>> saved to: {args.save_dir}")


if __name__ == "__main__":
    main()
