from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / "data.yaml"

sys.path = [
    item
    for item in sys.path
    if Path(item or ".").resolve() != ROOT
]
from ultralytics import YOLO, __version__ as ultralytics_version 


def validate_dataset() -> None:
    with DATA_YAML.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    names = config.get("names", [])
    class_count = len(names)
    if class_count != 3 or int(config.get("nc", class_count)) != 3:
        raise ValueError("data.yaml 必须定义且只能定义 3 个类别")

    dataset_root = Path(config.get("path", ROOT))
    if not dataset_root.is_absolute():
        dataset_root = (DATA_YAML.parent / dataset_root).resolve()

    for split in ("train", "val"):
        image_dir = dataset_root / config[split]
        label_dir = Path(str(image_dir).replace("/images/", "/labels/"))
        images = sorted(image_dir.glob("*.jpg"))
        if not images:
            raise ValueError(f"{split} 集没有 JPG 图片: {image_dir}")

        counts: Counter[int] = Counter()
        for image_path in images:
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.is_file():
                raise FileNotFoundError(f"缺少标签: {label_path}")
            for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
                fields = line.split()
                if len(fields) != 5:
                    raise ValueError(f"{label_path}:{line_number} 必须为 5 列")
                class_value = float(fields[0])
                class_id = int(class_value)
                x, y, width, height = map(float, fields[1:])
                if class_value != class_id or not 0 <= class_id < class_count:
                    raise ValueError(f"{label_path}:{line_number} 类别 ID 非法")
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
                    raise ValueError(f"{label_path}:{line_number} 边界框坐标非法")
                counts[class_id] += 1

        summary = ", ".join(f"类别 {i}: {counts[i]}" for i in range(class_count))
        print(f"[数据检查] {split}: {len(images)} 张，{sum(counts.values())} 个目标（{summary}）")

    print("[提醒] val 中类别 2 只有 1 个目标，指标波动会较大，因此早停 patience 设得较大。")


def train_yolov8(args: argparse.Namespace):
    validate_dataset()
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    if not model_path.is_file():
        raise FileNotFoundError(f"找不到预训练权重: {model_path}")

    print(f"[环境] Ultralytics {ultralytics_version}，模型 {model_path.name}")
    model = YOLO(str(model_path))
    return model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,       # 给小数据集足够的收敛时间
        patience=args.patience,   # 避免欠拟合
        batch=args.batch,
        imgsz=640,
        device=args.device,
        workers=args.workers,
        name="data_yolov8n",
        pretrained=True,
        optimizer="AdamW",
        lr0=1e-3,
        lrf=1e-2,
        cos_lr=True,
        warmup_epochs=5.0,
        weight_decay=5e-4,
        # 固定相机、纯色背景、小目标：增强适中，不使用容易制造伪样本的 MixUp。
        hsv_h=0.01,
        hsv_s=0.4,
        hsv_v=0.3,
        degrees=8.0,
        translate=0.10,
        scale=0.35,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.5,
        mixup=0.0,
        close_mosaic=20,         # 最后 20 轮用真实图像分布精调
        amp=True,
        cache="ram",
        seed=42,
        deterministic=True,
        plots=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 data/ 三分类 YOLOv8 模型")
    parser.add_argument("--model", default="yolov8n.pt", help="预训练权重")
    parser.add_argument("--epochs", type=int, default=200, help="最大训练轮数")
    parser.add_argument("--patience", type=int, default=25, help="早停等待轮数，0 为禁用")
    parser.add_argument("--batch", type=int, default=16, help="显存不足时改为 8")
    parser.add_argument("--device", default="0", help="例如 0、0,1 或 cpu")
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


if __name__ == "__main__":
    train_yolov8(parse_args())
