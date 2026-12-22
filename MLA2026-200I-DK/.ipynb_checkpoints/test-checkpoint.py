import os
from ultralytics import YOLO

# 加载模型
model = YOLO('best.pt')

# 测试数据目录
test_dir = r'test_data'

# 确保输出目录存在
os.makedirs('results', exist_ok=True)

# 遍历目录中的所有图片
for filename in os.listdir(test_dir):
    # 只处理图片文件
    if not filename.lower().endswith(('.jpg')):
        continue

    img_path = os.path.join(test_dir, filename)

    # 推理
    results = model(img_path)

    # 打印检测结果
    #results[0].show()  # 显示图片

    # 保存结果，用原文件名避免覆盖
    save_path = os.path.join('results', filename)
    results[0].save(save_path)
    print(f'已保存: {save_path}')
