from ultralytics import YOLO

# 1. 加载你的 .pt 模型文件（请替换为实际路径）
model = YOLO("best.pt")

# 2. 导出为 ONNX 格式
# 导出的 .onnx 文件会默认保存在与原 .pt 文件相同的目录下
model.export(format="onnx")
