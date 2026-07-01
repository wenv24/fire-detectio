"""
数据探索脚本 - 分析火情数据集
输出统计图表到 outputs/exploration/
运行: python scripts/explore_data.py
"""
import sys
import json
import random
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    TRAIN_IMG_DIR, TRAIN_COCO_FILE, TRAIN_IMAGE_LABEL_FILE,
    CLASS_NAMES, OUTPUT_DIR
)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_style("whitegrid")
random.seed(42)

EXPLORE_OUTPUT = OUTPUT_DIR / "exploration"
EXPLORE_OUTPUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. 数据集整体概览
# ============================================================
def dataset_overview():
    """加载并打印数据集整体信息"""
    print(f"\n{'='*60}")
    print("📊 数据集整体概览")
    print(f"{'='*60}")

    with open(TRAIN_COCO_FILE, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = coco["images"]
    annotations = coco["annotations"]
    categories = coco["categories"]

    # COCO 标注中的正样本
    coco_positive_ids = set(a["image_id"] for a in annotations)

    # 加载图像级标签
    with open(TRAIN_IMAGE_LABEL_FILE, "r", encoding="utf-8") as f:
        image_labels = json.load(f)

    # 构建 file_name → image_id 映射
    fn_to_id = {img["file_name"]: img["id"] for img in images}

    # 图像级统计
    img_level_pos = sum(1 for v in image_labels.values() if v == 1)
    img_level_neg = sum(1 for v in image_labels.values() if v == 0)

    print(f"\n  📷 图片总数:       {len(images)}")
    print(f"  🏷️  检测框标注总数: {len(annotations)}")
    print(f"  📦 类别:           {categories[0]['name']} (id={categories[0]['id']})")

    print(f"\n  --- 图像级标签 (train_image.json) ---")
    print(f"  🔥 有火焰: {img_level_pos} ({img_level_pos/len(image_labels)*100:.1f}%)")
    print(f"  ✅ 无火焰: {img_level_neg} ({img_level_neg/len(image_labels)*100:.1f}%)")

    print(f"\n  --- COCO 检测标注 (train_coco.json) ---")
    print(f"  🔥 有检测框: {len(coco_positive_ids)} ({len(coco_positive_ids)/len(images)*100:.1f}%)")
    print(f"  ✅ 无检测框: {len(images) - len(coco_positive_ids)} ({(len(images)-len(coco_positive_ids))/len(images)*100:.1f}%)")

    # 交叉验证
    print(f"\n  --- 两套标注一致性 ---")
    img_label_pos_ids = set()
    for fn, label in image_labels.items():
        if label == 1 and fn in fn_to_id:
            img_label_pos_ids.add(fn_to_id[fn])

    both_pos = len(img_label_pos_ids & coco_positive_ids)
    only_img_label = len(img_label_pos_ids - coco_positive_ids)
    only_coco = len(coco_positive_ids - img_label_pos_ids)
    print(f"  两套都标为有火:     {both_pos}")
    print(f"  仅图像级标有火:     {only_img_label} (有火焰但无检测框)")
    print(f"  仅 COCO 有检测框:   {only_coco}")

    return coco, image_labels, fn_to_id


# ============================================================
# 2. 图像属性分析
# ============================================================
def analyze_image_properties(images: list):
    print(f"\n{'='*60}")
    print("📐 图像属性分析")
    print(f"{'='*60}")

    widths = np.array([img["width"] for img in images])
    heights = np.array([img["height"] for img in images])

    print(f"\n  宽度:  min={widths.min()}, max={widths.max()}, mean={widths.mean():.0f}, median={np.median(widths):.0f}")
    print(f"  高度:  min={heights.min()}, max={heights.max()}, mean={heights.mean():.0f}, median={np.median(heights):.0f}")
    print(f"  宽高比: min={(widths/heights).min():.2f}, max={(widths/heights).max():.2f}, mean={(widths/heights).mean():.2f}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].scatter(widths, heights, alpha=0.5, s=10, c="steelblue")
    axes[0].set_xlabel("Width (px)")
    axes[0].set_ylabel("Height (px)")
    axes[0].set_title(f"Image Size Distribution (n={len(widths)})")

    axes[1].hist(widths, bins=30, color="steelblue", edgecolor="white", alpha=0.8)
    axes[1].set_xlabel("Width (px)")
    axes[1].set_ylabel("Count")
    axes[1].set_title(f"Width Distribution (median={np.median(widths):.0f})")

    axes[2].hist(heights, bins=30, color="coral", edgecolor="white", alpha=0.8)
    axes[2].set_xlabel("Height (px)")
    axes[2].set_ylabel("Count")
    axes[2].set_title(f"Height Distribution (median={np.median(heights):.0f})")

    plt.tight_layout()
    save_path = EXPLORE_OUTPUT / "01_image_properties.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 图表已保存: {save_path}")


# ============================================================
# 3. 标注分析
# ============================================================
def analyze_annotations(annotations: list, images: list):
    print(f"\n{'='*60}")
    print("🏷️  检测框标注分析")
    print(f"{'='*60}")

    image_ann_count = Counter(a["image_id"] for a in annotations)
    counts = list(image_ann_count.values())

    bbox_areas = np.array([a["bbox"][2] * a["bbox"][3] for a in annotations])
    bbox_widths = np.array([a["bbox"][2] for a in annotations])
    bbox_heights = np.array([a["bbox"][3] for a in annotations])

    print(f"\n  每图标注数:  min={min(counts)}, max={max(counts)}, mean={np.mean(counts):.1f}, median={np.median(counts):.0f}")
    print(f"  标注框面积:  min={bbox_areas.min():.0f}px², max={bbox_areas.max():.0f}px², mean={bbox_areas.mean():.0f}px²")
    print(f"  标注框宽:    min={bbox_widths.min():.0f}, max={bbox_widths.max():.0f}, mean={bbox_widths.mean():.0f}")
    print(f"  标注框高:    min={bbox_heights.min():.0f}, max={bbox_heights.max():.0f}, mean={bbox_heights.mean():.0f}")

    small = (bbox_areas < 32**2).sum()
    medium = ((32**2 <= bbox_areas) & (bbox_areas < 96**2)).sum()
    large = (bbox_areas >= 96**2).sum()
    print(f"  小目标(<32²px):  {small} ({small/len(bbox_areas)*100:.1f}%)")
    print(f"  中目标(32²~96²): {medium} ({medium/len(bbox_areas)*100:.1f}%)")
    print(f"  大目标(≥96²px):  {large} ({large/len(bbox_areas)*100:.1f}%)")

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    axes[0, 0].hist(counts, bins=min(50, max(counts) + 1), color="steelblue", edgecolor="white")
    axes[0, 0].set_xlabel("Annotations per Image")
    axes[0, 0].set_title("Annotations per Image Distribution")

    axes[0, 1].hist(np.log10(bbox_areas + 1), bins=50, color="coral", edgecolor="white")
    axes[0, 1].set_xlabel("log10(BBox Area)")
    axes[0, 1].set_title("BBox Area Distribution (log scale)")

    ratios = np.clip(bbox_widths / (bbox_heights + 1e-6), 0.1, 5)
    axes[0, 2].hist(ratios, bins=50, color="green", edgecolor="white")
    axes[0, 2].set_xlabel("Aspect Ratio (W/H)")
    axes[0, 2].set_title("BBox Aspect Ratio Distribution")

    axes[1, 0].scatter(bbox_widths, bbox_heights, alpha=0.3, s=5, c="steelblue")
    lim_max = max(bbox_widths.max(), bbox_heights.max())
    axes[1, 0].plot([0, lim_max], [0, lim_max], "r--", alpha=0.5, label="1:1")
    axes[1, 0].set_xlabel("BBox Width (px)")
    axes[1, 0].set_ylabel("BBox Height (px)")
    axes[1, 0].set_title("BBox Width vs Height")
    axes[1, 0].legend()

    axes[1, 1].pie([small, medium, large], labels=["Small", "Medium", "Large"],
                   autopct="%1.1f%%", colors=["#ff9999", "#66b3ff", "#99ff99"])
    axes[1, 1].set_title("Object Size (COCO Standard)")

    id_to_size = {img["id"]: (img["width"], img["height"]) for img in images}
    cx = [(a["bbox"][0] + a["bbox"][2]/2) / id_to_size[a["image_id"]][0] for a in annotations]
    cy = [(a["bbox"][1] + a["bbox"][3]/2) / id_to_size[a["image_id"]][1] for a in annotations]
    axes[1, 2].hist2d(cx, cy, bins=20, cmap="YlOrRd")
    axes[1, 2].set_xlabel("Normalized X")
    axes[1, 2].set_ylabel("Normalized Y")
    axes[1, 2].set_title("BBox Center Position Heatmap")
    axes[1, 2].invert_yaxis()

    plt.tight_layout()
    save_path = EXPLORE_OUTPUT / "02_annotation_analysis.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 图表已保存: {save_path}")


# ============================================================
# 4. 图像级标签统计
# ============================================================
def analyze_image_labels(image_labels: dict, fn_to_id: dict):
    print(f"\n{'='*60}")
    print("🏷️  图像级标签深入分析")
    print(f"{'='*60}")

    labels = list(image_labels.values())
    pos = sum(1 for v in labels if v == 1)
    neg = sum(1 for v in labels if v == 0)
    print(f"\n  正样本 (fire=1): {pos} ({pos/len(labels)*100:.1f}%)")
    print(f"  负样本 (fire=0): {neg} ({neg/len(labels)*100:.1f}%)")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].bar(["No Fire (0)", "Fire (1)"], [neg, pos], color=["#66b3ff", "#ff6b6b"])
    axes[0].set_ylabel("Image Count")
    axes[0].set_title("Image-Level Label Distribution")
    for i, (v, label) in enumerate(zip([neg, pos], ["No Fire", "Fire"])):
        axes[0].text(i, v + 5, f"{v}\n({v/len(labels)*100:.1f}%)", ha="center", fontsize=11)

    # 按文件名前缀统计
    prefixes = Counter()
    for fn in image_labels:
        prefix = fn.split("_")[0]
        prefixes[prefix] += 1

    top_prefixes = prefixes.most_common(6)
    axes[1].barh([p for p, _ in top_prefixes], [c for _, c in top_prefixes], color="steelblue")
    axes[1].set_xlabel("Count")
    axes[1].set_title("Images by Source (filename prefix)")
    for i, (p, c) in enumerate(top_prefixes):
        pos_p = sum(1 for fn, v in image_labels.items() if fn.startswith(p) and v == 1)
        axes[1].text(c + 2, i, f"total={c}, fire={pos_p}", va="center", fontsize=8)

    plt.tight_layout()
    save_path = EXPLORE_OUTPUT / "03_image_labels.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 图表已保存: {save_path}")


# ============================================================
# 5. 样本可视化
# ============================================================
def visualize_samples(coco: dict, image_labels: dict, fn_to_id: dict, num_samples: int = 16):
    print(f"\n{'='*60}")
    print("🖼️  样本可视化")
    print(f"{'='*60}")

    images = coco["images"]
    ann_by_image = defaultdict(list)
    for ann in coco["annotations"]:
        ann_by_image[ann["image_id"]].append(ann)

    id_to_image = {img["id"]: img for img in images}

    # 选取样本：部分有火，部分无火
    fire_files = [fn for fn, v in image_labels.items() if v == 1]
    no_fire_files = [fn for fn, v in image_labels.items() if v == 0]

    n_each = num_samples // 2
    sampled_fire = random.sample(fire_files, min(n_each, len(fire_files)))
    sampled_nofire = random.sample(no_fire_files, min(n_each, len(no_fire_files)))
    sampled_files = sampled_fire + sampled_nofire

    cols = 4
    rows = (len(sampled_files) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    axes = axes.flatten()

    for i, fn in enumerate(sampled_files):
        img_path = TRAIN_IMG_DIR / fn
        img_id = fn_to_id.get(fn)
        ax = axes[i]

        if img_path.exists():
            try:
                img = Image.open(img_path)
                ax.imshow(img)
            except Exception:
                ax.text(0.5, 0.5, "Load Error", transform=ax.transAxes, ha="center")

            if img_id and img_id in ann_by_image:
                for ann in ann_by_image[img_id]:
                    x, y, w, h = ann["bbox"]
                    ax.add_patch(plt.Rectangle((x, y), w, h, linewidth=2, edgecolor="red", facecolor="none"))

            label_val = image_labels.get(fn, -1)
            emoji = "🔥" if label_val == 1 else "✅"
            ax.set_title(f"{emoji} {fn[:35]}", fontsize=8,
                        color="red" if label_val == 1 else "green")
        else:
            ax.text(0.5, 0.5, "Not Found", transform=ax.transAxes, ha="center")
            ax.set_title(fn[:40], fontsize=7)

        ax.axis("off")

    for j in range(len(sampled_files), len(axes)):
        axes[j].axis("off")

    plt.suptitle("Random Samples (Red Box = Detection BBox, 🔥=Fire, ✅=No Fire)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_path = EXPLORE_OUTPUT / "04_samples.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 图表已保存: {save_path} (展示了 {len(sampled_files)} 张样本)")


# ============================================================
# 6. 数据质量检查
# ============================================================
def data_quality_check(coco: dict, image_labels: dict, fn_to_id: dict):
    print(f"\n{'='*60}")
    print("🔍 数据质量检查")
    print(f"{'='*60}")

    images = coco["images"]
    annotations = coco["annotations"]
    issues = []

    # 1. 检查缺失图片
    print("\n  检查实际图片文件...")
    missing = []
    for img in tqdm(images, desc="  检查图片"):
        fn = img["file_name"]
        if fn not in image_labels:
            issues.append(f"图片 {fn} 在 train_image.json 中缺少标签")
        if not (TRAIN_IMG_DIR / fn).exists():
            missing.append(fn)
    if missing:
        print(f"    ⚠ 缺失 {len(missing)} 张图片文件")
        issues.append(f"缺失 {len(missing)} 张图片文件")

    # 2. 检查标注框越界
    print("  检查标注框越界...")
    id_to_image = {img["id"]: img for img in images}
    oob = 0
    for ann in annotations:
        img_info = id_to_image.get(ann["image_id"], {})
        iw, ih = img_info.get("width", 1e9), img_info.get("height", 1e9)
        x, y, w, h = ann["bbox"]
        if x < 0 or y < 0 or x + w > iw or y + h > ih:
            oob += 1
    if oob:
        print(f"    ⚠ {oob} 个标注框越界")
        issues.append(f"{oob} 个标注框越界")

    # 3. 检查零面积标注
    zero = sum(1 for a in annotations if a["bbox"][2] * a["bbox"][3] == 0)
    if zero:
        print(f"    ⚠ {zero} 个零面积标注")
        issues.append(f"{zero} 个零面积标注")

    # 4. 检查多余的 image_labels 中没有对应图片的情况
    extra_labels = set(image_labels.keys()) - set(fn_to_id.keys())
    if extra_labels:
        print(f"    ⚠ {len(extra_labels)} 个图像级标签文件名不在 COCO images 中")
        issues.append(f"{len(extra_labels)} 个多余标签")

    # 5. 打印来源分布
    print(f"\n  图片文件格式:")
    formats = Counter()
    for img in images:
        ext = Path(img["file_name"]).suffix
        formats[ext] += 1
    for ext, count in formats.most_common():
        print(f"    {ext}: {count}")

    print(f"\n  图片来源分布 (文件名前缀):")
    prefixes = Counter()
    for img in images:
        prefix = img["file_name"].split("_")[0]
        prefixes[prefix] += 1
    for prefix, count in prefixes.most_common():
        print(f"    {prefix}: {count}")

    print(f"\n  {'='*40}")
    if issues:
        print(f"  ⚠ 发现 {len(issues)} 个问题:")
        for issue in issues:
            print(f"    - {issue}")
    else:
        print(f"  ✅ 数据质量检查通过")
    print(f"  {'='*40}")

    return issues


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 60)
    print("🔥 火情检测数据集 - 数据探索")
    print("=" * 60)

    # 确认文件存在
    if not TRAIN_COCO_FILE.exists():
        print(f"\n❌ 未找到 {TRAIN_COCO_FILE}")
        return
    if not TRAIN_IMAGE_LABEL_FILE.exists():
        print(f"\n❌ 未找到 {TRAIN_IMAGE_LABEL_FILE}")
        return
    if not TRAIN_IMG_DIR.exists():
        print(f"\n❌ 未找到图片目录 {TRAIN_IMG_DIR}")
        return

    print(f"\n📂 COCO 标注: {TRAIN_COCO_FILE}")
    print(f"📂 图像级标签: {TRAIN_IMAGE_LABEL_FILE}")
    print(f"📂 图片目录: {TRAIN_IMG_DIR}")

    # 1. 概览
    coco, image_labels, fn_to_id = dataset_overview()

    # 2. 图像属性
    analyze_image_properties(coco["images"])

    # 3. 检测框标注分析
    analyze_annotations(coco["annotations"], coco["images"])

    # 4. 图像级标签
    analyze_image_labels(image_labels, fn_to_id)

    # 5. 样本可视化
    visualize_samples(coco, image_labels, fn_to_id)

    # 6. 数据质量
    data_quality_check(coco, image_labels, fn_to_id)

    print(f"\n{'='*60}")
    print(f"✅ 数据探索完成！")
    print(f"📁 所有图表保存在: {EXPLORE_OUTPUT}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
