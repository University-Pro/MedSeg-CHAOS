"""读取 Datasets/Chaos 的 CHAOS 多模态 MR 数据加载器。

首次运行若目录不存在，会自动解压同目录下的 TrainSets.zip / TestSets.zip。
split:
  train  TrainSets/MR 18 位有标签训练患者
  test   TrainSets/MR 本地测试患者 [3, 39]（TestSets 官方无 GT）
  infer  TestSets/MR 20 位无标签测试患者（别名 unlabeled / testset）
每样本: T1-In + T1-Out + T2-SPIR + 标签(0背景/1肝/2右肾/3左肾/4脾)，T1/T2 按物理 z 最近层面配对。
可视化: python DataLoader.py --visualize --vis_dir ./Visualization
"""

import os
import re
import argparse
import shutil
import zipfile
from collections import OrderedDict

import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
from PIL import Image, ImageDraw, ImageFont

CLASS_COLORS = {
    1: (255, 64, 64),    # Liver
    2: (64, 220, 96),    # Right Kidney
    3: (64, 128, 255),   # Left Kidney
    4: (255, 200, 64),   # Spleen
}
CLASS_NAMES = {
    1: "Liver",
    2: "Right Kidney",
    3: "Left Kidney",
    4: "Spleen",
}


def ensure_extracted(base_dir, name):
    """若 base_dir/name 不存在但有 base_dir/name.zip，则解压（zip 内为 CT/、MR/ 等顶层目录）。"""
    base_dir = os.path.abspath(base_dir)
    target = os.path.join(base_dir, name)
    if os.path.isdir(target):
        return True
    zip_path = os.path.join(base_dir, name + ".zip")
    if not os.path.isfile(zip_path):
        return False
    tmp = os.path.join(base_dir, name + ".extracting")
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    print(f"[解压] 首次运行，正在解压 {zip_path} ...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(tmp)
    os.replace(tmp, target)
    print(f"[解压] 完成: {target}")
    return True


class CHAOSTransforms:
    def __init__(self, mode="train"):
        self.mode = mode
        norm_mean = (0.5, 0.5, 0.5)
        norm_std = (0.5, 0.5, 0.5)
        # image 输入已 MinMax 到 [0,1]，max_pixel_value=1.0 将其映射到 [-1,1]
        normalize = A.Normalize(mean=norm_mean, std=norm_std, max_pixel_value=1.0)
        if mode == "train":
            self.transform = A.Compose([
                A.Resize(256, 256),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Rotate(limit=15, p=0.5),
                normalize,
                ToTensorV2()
            ])
        else:
            self.transform = A.Compose([
                A.Resize(256, 256),
                normalize,
                ToTensorV2()
            ])

    def __call__(self, sample):
        image = sample["image"].transpose(1, 2, 0)  # (C,H,W) -> (H,W,C)
        label = sample.get("label")
        if label is not None:
            augmented = self.transform(image=image, mask=label)
            return {"image": augmented["image"], "label": augmented["mask"].long()}
        augmented = self.transform(image=image)
        return {"image": augmented["image"]}


class CHAOSMultiModalDataset(Dataset):
    TRAIN_IDS = [1, 2, 5, 8, 10, 13, 15, 19, 20, 21, 22, 31, 32, 33, 34, 36, 37, 38]
    TEST_IDS = [3, 39]
    UNLABELED_ALIASES = ("infer", "unlabeled", "testset")

    def __init__(self, base_dir="./Datasets/Chaos", split="train", transform=None,
                 cache_size=2, image_size=256):
        self._base_dir = os.path.abspath(base_dir)
        self.split = split
        self.image_size = image_size
        self.transform = transform or CHAOSTransforms(mode="train" if split == "train" else "test")
        self.cache_size = cache_size
        self._cache = OrderedDict()
        self.sample_list = []

        if split in ("train", "test"):
            ensure_extracted(self._base_dir, "TrainSets")
            mr_dir = os.path.join(self._base_dir, "TrainSets", "MR")
            patient_ids = self.TRAIN_IDS if split == "train" else self.TEST_IDS
            self.has_label = True
        elif split in self.UNLABELED_ALIASES:
            ensure_extracted(self._base_dir, "TestSets")
            mr_dir = os.path.join(self._base_dir, "TestSets", "MR")
            patient_ids = self._discover_patient_ids(mr_dir)
            self.has_label = False
        else:
            raise ValueError(f"未知 split: {split!r}，可选: train / test / infer")

        if not os.path.isdir(mr_dir):
            raise FileNotFoundError(
                f"找不到目录: {mr_dir}，请确认 base_dir 指向 Chaos NPZ 目录（默认 ./Datasets/Chaos）"
            )

        print(f"[{split.upper()}] 正在扫描 Chaos NPZ 并构建样本列表...")
        for pid in patient_ids:
            npz_path = os.path.join(mr_dir, f"Patient{pid}.npz")
            if not os.path.isfile(npz_path):
                print(f"  [跳过] 缺少 {npz_path}")
                continue

            with np.load(npz_path) as data:
                t1_slices = data["t1_inphase_slices"]
                t1_out_slices = data["t1_outphase_slices"]
                t2_slices = data["t2_slices"]
                has_z = ("t1_inphase_z" in data.files) and ("t2_z" in data.files)
                t1_z = data["t1_inphase_z"] if has_z else None
                t2_z = data["t2_z"] if has_z else None
                has_label = self.has_label and ("t1_label" in data.files)

            n_t1 = len(t1_slices)
            n_t2 = len(t2_slices)
            for i in range(n_t1):
                if has_z:
                    j = int(np.argmin(np.abs(t2_z - t1_z[i])))
                else:
                    j = int(round(i * (n_t2 - 1) / max(n_t1 - 1, 1)))
                self.sample_list.append({
                    "patient_id": pid,
                    "npz_path": npz_path,
                    "t1_idx": i,
                    "t2_idx": j,
                    "t1_slice_id": int(t1_slices[i]),
                    "t1_out_slice_id": int(t1_out_slices[i]),
                    "t2_slice_id": int(t2_slices[j]),
                    "has_label": has_label,
                })

        self.sample_list.sort(key=lambda x: (x["patient_id"], x["t1_idx"]))
        n_patients = len({s["patient_id"] for s in self.sample_list})
        print(f"[{split.upper()}] 构建完成: {n_patients} 位患者, {len(self.sample_list)} 个多模态切片样本")

    @staticmethod
    def _discover_patient_ids(mr_dir):
        if not os.path.isdir(mr_dir):
            return []
        ids = []
        for name in os.listdir(mr_dir):
            m = re.match(r"^Patient(\d+)\.npz$", name)
            if m:
                ids.append(int(m.group(1)))
        return sorted(ids)

    @staticmethod
    def _normalize_slice(slice_arr):
        val_min = float(slice_arr.min())
        val_max = float(slice_arr.max())
        if val_max - val_min == 0:
            return np.zeros_like(slice_arr, dtype=np.float32)
        return (slice_arr - val_min) / (val_max - val_min)

    def _resize_image(self, arr):
        if arr.shape[:2] != (self.image_size, self.image_size):
            arr = cv2.resize(arr, (self.image_size, self.image_size),
                             interpolation=cv2.INTER_LINEAR)
        return arr.astype(np.float32)

    def _resize_label(self, arr):
        if arr.shape[:2] != (self.image_size, self.image_size):
            arr = cv2.resize(arr.astype(np.uint8), (self.image_size, self.image_size),
                             interpolation=cv2.INTER_NEAREST)
        return arr.astype(np.int32)

    def _load_patient(self, npz_path):
        if npz_path in self._cache:
            self._cache.move_to_end(npz_path)
            return self._cache[npz_path]
        with np.load(npz_path) as data:
            patient = {k: data[k] for k in data.files}
        self._cache[npz_path] = patient
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return patient

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        item = self.sample_list[idx]
        data = self._load_patient(item["npz_path"])

        t1_in = self._resize_image(self._normalize_slice(data["t1_inphase"][item["t1_idx"]]))
        t1_out = self._resize_image(self._normalize_slice(data["t1_outphase"][item["t1_idx"]]))
        t2 = self._resize_image(self._normalize_slice(data["t2spir"][item["t2_idx"]]))

        sample = {"image": np.stack([t1_in, t1_out, t2], axis=0)}
        if item["has_label"]:
            sample["label"] = self._resize_label(data["t1_label"][item["t1_idx"]])
        return self.transform(sample)


def _to_uint8(arr, clip_low=None, clip_high=None):
    arr = arr.astype(np.float32)
    if clip_low is not None:
        arr = np.clip(arr, clip_low, clip_high)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo <= 1e-6:
        return np.zeros(arr.shape, dtype=np.uint8)
    return ((arr - lo) / (hi - lo) * 255.0).astype(np.uint8)


def _gray_to_rgb(gray):
    return np.stack([gray, gray, gray], axis=-1)


def _window_ct(arr):
    return _to_uint8(arr, clip_low=-140.0, clip_high=260.0)  # 腹部窗


def _label_to_rgb(lab):
    rgb = np.zeros(lab.shape + (3,), dtype=np.uint8)
    for cls, color in CLASS_COLORS.items():
        rgb[lab == cls] = color
    return rgb


def _overlay(gray_u8, lab, alpha=0.45):
    rgb = _gray_to_rgb(gray_u8).astype(np.float32)
    for cls, color in CLASS_COLORS.items():
        mask = lab == cls
        if mask.any():
            rgb[mask] = (1 - alpha) * rgb[mask] + alpha * np.array(color, dtype=np.float32)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _get_font(size=14):
    for name in ("arial.ttf", "C:/Windows/Fonts/arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _compose_and_save(panels, out_path, header):
    header_h, title_h, gap = 30, 20, 6
    font_header = _get_font(15)
    font_title = _get_font(13)
    widths = [p.shape[1] for p, _ in panels]
    heights = [p.shape[0] for p, _ in panels]
    total_w = sum(widths) + gap * (len(panels) + 1)
    canvas_h = header_h + title_h + max(heights) + gap

    canvas = Image.new("RGB", (total_w, canvas_h), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 6), header, fill=(235, 235, 235), font=font_header)
    x = gap
    for (arr, title), w in zip(panels, widths):
        draw.text((x, header_h + 2), title, fill=(210, 210, 210), font=font_title)
        canvas.paste(Image.fromarray(arr), (x, header_h + title_h))
        x += w + gap

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path)
    return out_path


def visualize_mr_slice(npz_path, t1_idx, t2_idx, out_path, title=None):
    with np.load(npz_path) as data:
        t1_in = data["t1_inphase"][t1_idx]
        t1_out = data["t1_outphase"][t1_idx]
        t2 = data["t2spir"][t2_idx]
        t1_in_slice = int(data["t1_inphase_slices"][t1_idx])
        t2_slice = int(data["t2_slices"][t2_idx])
        lab = data["t1_label"][t1_idx] if "t1_label" in data.files else None

    t1_in_u8 = _to_uint8(t1_in)
    panels = [
        (_gray_to_rgb(t1_in_u8), "T1 InPhase"),
        (_gray_to_rgb(_to_uint8(t1_out)), "T1 OutPhase"),
        (_gray_to_rgb(_to_uint8(t2)), "T2-SPIR"),
    ]
    if lab is not None:
        panels.append((_label_to_rgb(lab), "GT Mask"))
        panels.append((_overlay(t1_in_u8, lab), "GT Overlay"))

    name = os.path.splitext(os.path.basename(npz_path))[0]
    classes = ""
    if lab is not None:
        present = [CLASS_NAMES[c] for c in CLASS_COLORS if np.any(lab == c)]
        classes = " | GT: " + (", ".join(present) if present else "empty")
    header = title or f"{name} | T1-In #{t1_in_slice} | T2 #{t2_slice}{classes}"
    return _compose_and_save(panels, out_path, header)


def visualize_ct_slice(npz_path, idx, out_path, title=None):
    with np.load(npz_path) as data:
        img = data["img"][idx]
        slice_id = int(data["slices"][idx])
        lab = data["lab"][idx] if "lab" in data.files else None

    gray_u8 = _window_ct(img)
    panels = [(_gray_to_rgb(gray_u8), "CT (abdomen window)")]
    if lab is not None:
        panels.append((_label_to_rgb(lab), "GT Mask"))
        panels.append((_overlay(gray_u8, lab), "GT Overlay"))

    name = os.path.splitext(os.path.basename(npz_path))[0]
    header = title or f"{name} | slice #{slice_id}"
    return _compose_and_save(panels, out_path, header)


def _nearest_t2_idx(t1_z, t2_z, i):
    return int(np.argmin(np.abs(t2_z - t1_z[i])))


def generate_visualizations(base_dir="./Datasets/Chaos",
                            out_dir="./Visualization",
                            num_test_mr=4, num_train_ct=4, num_test_ct=2):
    base_dir = os.path.abspath(base_dir)
    out_dir = os.path.abspath(out_dir)
    ensure_extracted(base_dir, "TrainSets")
    ensure_extracted(base_dir, "TestSets")
    saved = []

    def patient_num(name):
        m = re.search(r"(\d+)", name)
        return int(m.group(1)) if m else 0

    mr_train_dir = os.path.join(base_dir, "TrainSets", "MR")
    if os.path.isdir(mr_train_dir):
        for fname in sorted(os.listdir(mr_train_dir), key=patient_num):
            if not fname.endswith(".npz"):
                continue
            npz_path = os.path.join(mr_train_dir, fname)
            with np.load(npz_path) as data:
                label = data["t1_label"]
                idx = int(np.argmax([(label[k] > 0).sum() for k in range(label.shape[0])]))
                t2_idx = _nearest_t2_idx(data["t1_inphase_z"], data["t2_z"], idx)
            out = os.path.join(out_dir, "TrainSets", "MR", fname.replace(".npz", ".png"))
            saved.append(visualize_mr_slice(npz_path, idx, t2_idx, out))

    mr_test_dir = os.path.join(base_dir, "TestSets", "MR")
    if os.path.isdir(mr_test_dir):
        files = sorted((f for f in os.listdir(mr_test_dir) if f.endswith(".npz")), key=patient_num)
        for fname in files[:num_test_mr]:
            npz_path = os.path.join(mr_test_dir, fname)
            with np.load(npz_path) as data:
                idx = data["t1_inphase"].shape[0] // 2
                t2_idx = _nearest_t2_idx(data["t1_inphase_z"], data["t2_z"], idx)
            out = os.path.join(out_dir, "TestSets", "MR", fname.replace(".npz", ".png"))
            saved.append(visualize_mr_slice(
                npz_path, idx, t2_idx, out, title=f"{fname[:-4]} (no GT) | middle slice"))

    ct_train_dir = os.path.join(base_dir, "TrainSets", "CT")
    if os.path.isdir(ct_train_dir):
        files = sorted((f for f in os.listdir(ct_train_dir) if f.endswith(".npz")), key=patient_num)
        for fname in files[:num_train_ct]:
            npz_path = os.path.join(ct_train_dir, fname)
            with np.load(npz_path) as data:
                label = data["lab"]
                idx = int(np.argmax([(label[k] > 0).sum() for k in range(label.shape[0])]))
            out = os.path.join(out_dir, "TrainSets", "CT", fname.replace(".npz", ".png"))
            saved.append(visualize_ct_slice(npz_path, idx, out))

    ct_test_dir = os.path.join(base_dir, "TestSets", "CT")
    if os.path.isdir(ct_test_dir):
        files = sorted((f for f in os.listdir(ct_test_dir) if f.endswith(".npz")), key=patient_num)
        for fname in files[:num_test_ct]:
            npz_path = os.path.join(ct_test_dir, fname)
            with np.load(npz_path) as data:
                idx = data["img"].shape[0] // 2
            out = os.path.join(out_dir, "TestSets", "CT", fname.replace(".npz", ".png"))
            saved.append(visualize_ct_slice(
                npz_path, idx, out, title=f"{fname[:-4]} (no GT) | middle slice"))

    print(f"可视化已生成: {len(saved)} 张 -> {out_dir}")
    for p in saved:
        print("  ", p)
    return saved


def run_dataloader_test(base_dir="./Datasets/Chaos"):
    print("\n--- 开始测试 Chaos NPZ DataLoader ---")
    for split, bs in (("train", 4), ("test", 2), ("infer", 2)):
        ds = CHAOSMultiModalDataset(base_dir=base_dir, split=split)
        if len(ds) == 0:
            print(f"[{split}] 无样本")
            continue
        loader = torch.utils.data.DataLoader(
            ds, batch_size=min(bs, len(ds)), shuffle=False, num_workers=0)
        batch = next(iter(loader))
        images = batch["image"]
        print(f"[{split}] 样本数: {len(ds)} | image: {tuple(images.shape)} {images.dtype} "
              f"范围 [{images.min():.3f}, {images.max():.3f}]")
        if "label" in batch:
            labels = batch["label"]
            print(f"          label: {tuple(labels.shape)} {labels.dtype} "
                  f"唯一值: {torch.unique(labels).tolist()}")
        else:
            print("          label: 无（官方 TestSets 无 GT）")
    print("--- DataLoader 测试完成 ---\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CHAOS NPZ DataLoader 测试与可视化")
    parser.add_argument("--base_dir", type=str, default="./Datasets/Chaos")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--vis_dir", type=str, default="./Visualization")
    parser.add_argument("--num_test_mr", type=int, default=4)
    parser.add_argument("--num_train_ct", type=int, default=4)
    parser.add_argument("--num_test_ct", type=int, default=2)
    args = parser.parse_args()

    run_dataloader_test(args.base_dir)
    if args.visualize:
        generate_visualizations(
            base_dir=args.base_dir,
            out_dir=args.vis_dir,
            num_test_mr=args.num_test_mr,
            num_train_ct=args.num_train_ct,
            num_test_ct=args.num_test_ct,
        )
