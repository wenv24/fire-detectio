"""
火情检测 YOLOv8 模型训练脚本
将 COCO 格式数据转换为 YOLO 格式并训练模型
运行: python scripts/train_model.py
"""
import sys
import json
import shutil
import random
from pathlib import Path

# 修复 Windows GBK 编码问题
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    TRAIN_IMG_DIR, TRAIN_COCO_FILE, OUTPUT_DIR, MODEL_DIR,
    MODEL_NAME, IMG_SIZE, EPOCHS, BATCH_SIZE, WORKERS,
    TRAIN_RATIO, CLASS_NAMES, NUM_CLASSES
)

# 自动检测可用设备
import torch
DEVICE = 0 if torch.cuda.is_available() else "cpu"
print(f"🖥  训练设备: {'GPU' if DEVICE == 0 else 'CPU'}")

# YOLO 数据集目录
YOLO_DIR = OUTPUT_DIR / "yolo_dataset"
YOLO_TRAIN_IMG = YOLO_DIR / "images" / "train"
YOLO_VAL_IMG = YOLO_DIR / "images" / "val"
YOLO_TRAIN_LBL = YOLO_DIR / "labels" / "train"
YOLO_VAL_LBL = YOLO_DIR / "labels" / "val"


def setup_yolo_dirs():
    """创建 YOLO 数据集目录结构"""
    for d in [YOLO_TRAIN_IMG, YOLO_VAL_IMG, YOLO_TRAIN_LBL, YOLO_VAL_LBL]:
        d.mkdir(parents=True, exist_ok=True)
    print(f"✅ YOLO 数据集目录已创建: {YOLO_DIR}")


def convert_coco_to_yolo():
    """将 COCO 标注转换为 YOLO 格式，按比例划分训练/验证集"""
    print(f"\n{'='*50}")
    print("📦 COCO → YOLO 格式转换")
    print(f"{'='*50}")

    with open(TRAIN_COCO_FILE, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = coco["images"]
    annotations = coco["annotations"]

    # 构建 image_id → 标注列表 的映射
    ann_by_image = {img["id"]: [] for img in images}
    for ann in annotations:
        if ann["image_id"] in ann_by_image:
            ann_by_image[ann["image_id"]].append(ann)

    # 构建 image_id → 图片信息 的映射
    id_to_image = {img["id"]: img for img in images}

    # 随机打乱并划分
    random.seed(42)
    shuffled = images.copy()
    random.shuffle(shuffled)

    split_idx = int(len(shuffled) * TRAIN_RATIO)
    train_images = shuffled[:split_idx]
    val_images = shuffled[split_idx:]

    print(f"  总图片: {len(images)}")
    print(f"  训练集: {len(train_images)} ({TRAIN_RATIO*100:.0f}%)")
    print(f"  验证集: {len(val_images)} ({(1-TRAIN_RATIO)*100:.0f}%)")

    def process_split(image_list, img_dir, lbl_dir, split_name):
        skipped = 0
        for img_info in tqdm(image_list, desc=f"  处理{split_name}集"):
            img_id = img_info["id"]
            fn = img_info["file_name"]
            src_path = TRAIN_IMG_DIR / fn

            if not src_path.exists():
                skipped += 1
                continue

            # 复制图片
            dst_img = img_dir / fn
            shutil.copy2(src_path, dst_img)

            # 生成 YOLO 标注文件
            img_w, img_h = img_info["width"], img_info["height"]
            txt_path = lbl_dir / f"{Path(fn).stem}.txt"

            with open(txt_path, "w") as f:
                for ann in ann_by_image.get(img_id, []):
                    x, y, w, h = ann["bbox"]

                    # 转换为 YOLO 归一化格式
                    x_center = (x + w / 2) / img_w
                    y_center = (y + h / 2) / img_h
                    w_norm = w / img_w
                    h_norm = h / img_h

                    # 确保值在 [0, 1] 范围内
                    x_center = max(0, min(1, x_center))
                    y_center = max(0, min(1, y_center))
                    w_norm = max(0, min(1, w_norm))
                    h_norm = max(0, min(1, h_norm))

                    # COCO 中只有一个类别 fire (id=0)
                    f.write(f"0 {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")

        if skipped:
            print(f"  ⚠ {split_name}集: {skipped} 张图片文件缺失")

    process_split(train_images, YOLO_TRAIN_IMG, YOLO_TRAIN_LBL, "训练")
    process_split(val_images, YOLO_VAL_IMG, YOLO_VAL_LBL, "验证")

    return len(train_images), len(val_images)


def create_yolo_yaml():
    """生成 YOLO 训练所需的 data.yaml"""
    yaml_path = YOLO_DIR / "data.yaml"

    # 使用绝对路径，Windows 下替换反斜杠
    config = {
        "path": str(YOLO_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": CLASS_NAMES,
        "nc": NUM_CLASSES,
    }

    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, allow_unicode=True, default_flow_style=False)

    print(f"\n✅ data.yaml 已生成: {yaml_path}")
    return yaml_path


def train_model(yaml_path: Path):
    """使用 YOLOv8 训练模型"""
    from ultralytics import YOLO

    print(f"\n{'='*50}")
    print(f"🚀 开始训练 {MODEL_NAME}")
    print(f"{'='*50}")
    print(f"  模型: {MODEL_NAME}")
    print(f"  输入尺寸: {IMG_SIZE}")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  设备: {'GPU' if DEVICE == 0 else 'CPU'}")

    # 加载预训练模型
    model = YOLO(f"{MODEL_NAME}.pt")

    # 训练
    results = model.train(
        data=str(yaml_path),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        workers=WORKERS,
        project=str(OUTPUT_DIR / "train_runs"),
        name=f"{MODEL_NAME}_fire_detect",
        exist_ok=True,
        verbose=True,
    )

    # 复制最佳模型到 models/ 目录
    best_src = OUTPUT_DIR / "train_runs" / f"{MODEL_NAME}_fire_detect" / "weights" / "best.pt"
    best_dst = MODEL_DIR / "best.pt"

    if best_src.exists():
        shutil.copy2(best_src, best_dst)
        print(f"\n✅ 最佳模型已保存: {best_dst}")
    else:
        print(f"\n⚠ 未找到最佳模型文件: {best_src}")

    return best_dst if best_dst.exists() else None


def main():
    print("=" * 60)
    print("🔥 火情检测 - YOLOv8 模型训练")
    print("=" * 60)

    # 1. 创建目录
    setup_yolo_dirs()

    # 2. 转换数据
    n_train, n_val = convert_coco_to_yolo()

    # 3. 生成 data.yaml
    yaml_path = create_yolo_yaml()

    # 4. 训练模型
    model_path = train_model(yaml_path)

    # 5. 总结
    print(f"\n{'='*50}")
    if model_path:
        print(f"✅ 训练完成！模型路径: {model_path}")
        print(f"📁 YOLO 数据集: {YOLO_DIR}")
        print(f"\n下一步: 运行 python app.py 启动检测界面")
    else:
        print("❌ 训练未成功完成，请检查错误信息")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
