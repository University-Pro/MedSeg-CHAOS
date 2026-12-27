"""将 Datasets/ChaosRaw 的 DICOM+Ground PNG 按患者聚合成 npz，输出到 Datasets/Chaos。

输出: {TrainSets,TestSets}/{CT,MR}/PatientX.npz
- CT: img (D,H,W) int16/int32, lab (D,H,W) uint8 {0,1}, slices, z；TestSets 无 lab
- MR: t1_inphase/t1_outphase (D1,H,W) uint16, t2spir (D2,H,W) uint16,
      t1_label/t2_label (D1/D2,H,W) uint8 0-4（仅 TrainSets）, *_slices, *_z
- MR 标签 63/126/189/252 -> 1/2/3/4；T1Dual Ground 由 InPhase/OutPhase 共用
用法: python DICOM2NPZ.py [--src Datasets/ChaosRaw] [--dst Datasets/Chaos] [--workers 4] [--overwrite]
"""

import argparse
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

MR_LABEL_RANGES = [
    (55, 70, 1),     # 肝脏
    (110, 135, 2),   # 右肾
    (175, 200, 3),   # 左肾
    (240, 255, 4),   # 脾脏
]


def read_dicom(path):
    image = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(image)
    if arr.ndim == 3:
        arr = arr[0]
    return arr, image.GetOrigin()[2]


def compact_int(arr):
    info16 = np.iinfo(np.int16)
    if arr.min() >= info16.min and arr.max() <= info16.max:
        return arr.astype(np.int16)
    return arr.astype(np.int32)


def compact_uint(arr):
    if arr.min() >= 0 and arr.max() <= 65535:
        return arr.astype(np.uint16)
    return arr.astype(np.int32)


def convert_ct_label(mask):
    return (mask > 0).astype(np.uint8)


def convert_mr_label(mask):
    lab = np.zeros(mask.shape, dtype=np.uint8)
    mapped = mask == 0
    for lo, hi, cls in MR_LABEL_RANGES:
        sel = (mask >= lo) & (mask <= hi)
        lab[sel] = cls
        mapped |= sel
    unknown = np.unique(mask[~mapped])
    if unknown.size > 0:
        raise ValueError(f"未知的 MR 标签像素值: {unknown[:10]}")
    return lab


def save_npz(dst, arrays):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, dst)


def _slice_id(path):
    return int(path.stem.replace("Slice", ""))


def task_ct_patient(patient_dir, dst):
    dcm_files = sorted((patient_dir / "DicomAnon").glob("Slice*.dcm"))
    if not dcm_files:
        raise FileNotFoundError(f"未找到 CT DICOM: {patient_dir}")

    gt_dir = patient_dir / "Ground"
    has_gt = gt_dir.is_dir()

    imgs, labs, slices, zs = [], [], [], []
    for dcm in dcm_files:
        idx = dcm.stem.replace("Slice", "")
        img, z = read_dicom(dcm)
        imgs.append(img)
        slices.append(int(idx))
        zs.append(z)
        if has_gt:
            png = gt_dir / f"LiverGT{idx}.png"
            if not png.is_file():
                raise FileNotFoundError(f"缺少 CT 标签: {png}")
            labs.append(convert_ct_label(np.asarray(Image.open(png))))

    arrays = {
        "img": compact_int(np.stack(imgs, axis=0)),
        "slices": np.asarray(slices, dtype=np.int32),
        "z": np.asarray(zs, dtype=np.float32),
    }
    if has_gt:
        arrays["lab"] = np.stack(labs, axis=0).astype(np.uint8)
    save_npz(dst, arrays)


def task_mr_patient(patient_dir, dst):
    # T1Dual
    t1_dir = patient_dir / "T1Dual"
    in_files = sorted((t1_dir / "DicomAnon" / "InPhase").glob("Slice*.dcm"))
    out_files = sorted((t1_dir / "DicomAnon" / "OutPhase").glob("Slice*.dcm"))
    if not in_files or not out_files:
        raise FileNotFoundError(f"未找到 T1Dual DICOM: {patient_dir}")
    if len(in_files) != len(out_files):
        raise RuntimeError(
            f"{patient_dir} T1Dual InPhase({len(in_files)}) 与 "
            f"OutPhase({len(out_files)}) 数量不一致"
        )

    gt_dir = t1_dir / "Ground"
    has_gt = gt_dir.is_dir()
    gt_files = sorted(gt_dir.glob("Slice*.png")) if has_gt else []
    if has_gt:
        if len(gt_files) != len(in_files):
            raise RuntimeError(
                f"{patient_dir} T1Dual Ground({len(gt_files)}) 与 "
                f"InPhase({len(in_files)}) 数量不一致"
            )
        if [f.stem for f in gt_files] != [f.stem for f in in_files]:
            raise RuntimeError(f"{patient_dir} T1Dual Ground 与 InPhase 文件名不对应")

    in_imgs, out_imgs, t1_labs = [], [], []
    in_slices, out_slices = [], []
    in_zs, out_zs = [], []
    for i, (in_dcm, out_dcm) in enumerate(zip(in_files, out_files)):
        in_img, in_z = read_dicom(in_dcm)
        out_img, out_z = read_dicom(out_dcm)
        if abs(in_z - out_z) > 0.5:
            raise RuntimeError(
                f"InPhase/OutPhase 层面位置不一致: {in_dcm} (z={in_z:.3f}) vs "
                f"{out_dcm} (z={out_z:.3f})"
            )
        in_imgs.append(in_img)
        out_imgs.append(out_img)
        in_slices.append(_slice_id(in_dcm))
        out_slices.append(_slice_id(out_dcm))
        in_zs.append(in_z)
        out_zs.append(out_z)
        if has_gt:
            t1_labs.append(convert_mr_label(np.asarray(Image.open(gt_files[i]))))

    # T2Spir
    t2_dir = patient_dir / "T2Spir"
    t2_files = sorted((t2_dir / "DicomAnon").glob("Slice*.dcm"))
    if not t2_files:
        raise FileNotFoundError(f"未找到 T2Spir DICOM: {patient_dir}")
    t2_gt_dir = t2_dir / "Ground"
    t2_has_gt = t2_gt_dir.is_dir()

    t2_imgs, t2_labs, t2_slices, t2_zs = [], [], [], []
    for dcm in t2_files:
        img, z = read_dicom(dcm)
        t2_imgs.append(img)
        t2_slices.append(_slice_id(dcm))
        t2_zs.append(z)
        if t2_has_gt:
            png = t2_gt_dir / f"{dcm.stem}.png"
            if not png.is_file():
                raise FileNotFoundError(f"缺少 T2Spir 标签: {png}")
            t2_labs.append(convert_mr_label(np.asarray(Image.open(png))))

    arrays = {
        "t1_inphase": compact_uint(np.stack(in_imgs, axis=0)),
        "t1_outphase": compact_uint(np.stack(out_imgs, axis=0)),
        "t1_inphase_slices": np.asarray(in_slices, dtype=np.int32),
        "t1_outphase_slices": np.asarray(out_slices, dtype=np.int32),
        "t1_inphase_z": np.asarray(in_zs, dtype=np.float32),
        "t1_outphase_z": np.asarray(out_zs, dtype=np.float32),
        "t2spir": compact_uint(np.stack(t2_imgs, axis=0)),
        "t2_slices": np.asarray(t2_slices, dtype=np.int32),
        "t2_z": np.asarray(t2_zs, dtype=np.float32),
    }
    if has_gt:
        arrays["t1_label"] = np.stack(t1_labs, axis=0).astype(np.uint8)
    if t2_has_gt:
        arrays["t2_label"] = np.stack(t2_labs, axis=0).astype(np.uint8)
    save_npz(dst, arrays)


def _patient_num(name):
    try:
        return int(name.replace("Patient", ""))
    except ValueError:
        return 0


def collect_tasks(src_root, dst_root, overwrite):
    tasks = []
    skipped = 0

    for split in ("TrainSets", "TestSets"):
        split_src = src_root / split
        split_dst = dst_root / split
        if not split_src.is_dir():
            print(f"[警告] 找不到 {split_src}，跳过 {split}")
            continue

        for name in ("Definitions.txt", "NotesPleaseRead.txt"):
            txt = split_src / name
            if txt.is_file():
                split_dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(txt, split_dst / name)

        ct_src = split_src / "CT"
        if ct_src.is_dir():
            for patient_dir in sorted(ct_src.iterdir(), key=lambda p: _patient_num(p.name)):
                if not patient_dir.is_dir():
                    continue
                dst = split_dst / "CT" / f"{patient_dir.name}.npz"
                if not overwrite and dst.is_file():
                    skipped += 1
                    continue
                tasks.append((task_ct_patient, (patient_dir, dst), dst))

        mr_src = split_src / "MR"
        if mr_src.is_dir():
            for patient_dir in sorted(mr_src.iterdir(), key=lambda p: _patient_num(p.name)):
                if not patient_dir.is_dir():
                    continue
                dst = split_dst / "MR" / f"{patient_dir.name}.npz"
                if not overwrite and dst.is_file():
                    skipped += 1
                    continue
                tasks.append((task_mr_patient, (patient_dir, dst), dst))

    return tasks, skipped


def run_task(func, args):
    func(*args)


def main():
    parser = argparse.ArgumentParser(description="将 CHAOS DICOM+PNG 转换为按患者聚合的 NPZ 缓存")
    parser.add_argument("--src", type=Path,
                        default=Path(__file__).resolve().parent / "Datasets" / "ChaosRaw")
    parser.add_argument("--dst", type=Path,
                        default=Path(__file__).resolve().parent / "Datasets" / "Chaos")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    parser.add_argument("--overwrite", action="store_true",
                        help="覆盖已存在的 npz（默认跳过）")
    args = parser.parse_args()

    src_root = args.src.resolve()
    dst_root = args.dst.resolve()
    if not src_root.is_dir():
        raise SystemExit(f"源目录不存在: {src_root}")

    print(f"源目录: {src_root}")
    print(f"输出目录: {dst_root}")
    print(f"并发线程: {args.workers}  覆盖已有文件: {args.overwrite}")

    t0 = time.time()
    tasks, skipped = collect_tasks(src_root, dst_root, args.overwrite)
    total = len(tasks) + skipped
    print(f"扫描完成: 共 {total} 个患者/模态 npz，待转换 {len(tasks)}，已存在跳过 {skipped}")

    if tasks:
        dst_root.mkdir(parents=True, exist_ok=True)
        done = 0
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(run_task, func, fargs) for func, fargs, _ in tasks]
            try:
                for fut in as_completed(futures):
                    fut.result()
                    done += 1
                    print(f"进度: {done}/{len(futures)}  ({time.time() - t0:.1f}s)", flush=True)
            except Exception:
                for fut in futures:
                    fut.cancel()
                raise

    print(f"完成! 共处理 {total} 个 npz，耗时 {time.time() - t0:.1f}s")
    print(f"输出目录: {dst_root}")


if __name__ == "__main__":
    main()
