import os
import ujson
import aicube
from media.sensor import *
from media.display import *
from media.media import *
from time import *
import nncase_runtime as nn
import ulab.numpy as np
import time
import utime
import image
import random
import gc
import utime

# 给定的数据点
img_pts = [
    [133, 61],
    [207, 55],
    [74, 35],
    [302, 46]
]
world_pts = [
    [0.19718, -0.09007],
    [0.18718, -0.0107],
    [0.15434, -0.15434],
    [0.19718, 0.09007]
]


# 矩阵运算函数
def matrix_transpose(matrix):
    """矩阵转置"""
    return [[matrix[j][i] for j in range(len(matrix))] for i in range(len(matrix[0]))]

def matrix_multiply(A, B):
    """矩阵乘法"""
    rows_A = len(A)
    cols_A = len(A[0])
    rows_B = len(B)
    cols_B = len(B[0])

    # 检查维度是否匹配
    if cols_A != rows_B:
        raise ValueError(f"矩阵维度不匹配: A[{rows_A}x{cols_A}] * B[{rows_B}x{cols_B}]")

    # 初始化结果矩阵
    result = [[0 for _ in range(cols_B)] for _ in range(rows_A)]

    # 矩阵乘法
    for i in range(rows_A):
        for j in range(cols_B):
            for k in range(cols_A):
                result[i][j] += A[i][k] * B[k][j]

    return result

def matrix_add_vector(matrix, vector):
    """矩阵与向量相加（逐元素）"""
    rows = len(matrix)
    cols = len(matrix[0])
    result = [[0 for _ in range(cols)] for _ in range(rows)]

    for i in range(rows):
        for j in range(cols):
            result[i][j] = matrix[i][j] + vector[j]

    return result

def scalar_multiply_matrix(scalar, matrix):
    """标量与矩阵相乘"""
    rows = len(matrix)
    cols = len(matrix[0])
    result = [[0 for _ in range(cols)] for _ in range(rows)]

    for i in range(rows):
        for j in range(cols):
            result[i][j] = scalar * matrix[i][j]

    return result

def matrix_subtract(A, B):
    """矩阵减法"""
    rows = len(A)
    cols = len(A[0])
    result = [[0 for _ in range(cols)] for _ in range(rows)]

    for i in range(rows):
        for j in range(cols):
            result[i][j] = A[i][j] - B[i][j]

    return result

def dot_product(v1, v2):
    """向量点积"""
    if len(v1) != len(v2):
        raise ValueError("向量长度不一致")
    return sum(v1[i] * v2[i] for i in range(len(v1)))

def cross_product(v1, v2):
    """三维向量叉积"""
    if len(v1) != 3 or len(v2) != 3:
        raise ValueError("叉积需要三维向量")
    return [
        v1[1] * v2[2] - v1[2] * v2[1],
        v1[2] * v2[0] - v1[0] * v2[2],
        v1[0] * v2[1] - v1[1] * v2[0]
    ]

def matrix_inverse_3x3(matrix):
    """计算3x3矩阵的逆矩阵"""
    # 检查是否为3x3矩阵
    if len(matrix) != 3 or len(matrix[0]) != 3:
        raise ValueError("需要3x3矩阵")

    # 计算行列式
    det = (matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1]) -
           matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0]) +
           matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0]))

    if abs(det) < 1e-10:
        raise ValueError("矩阵不可逆")

    inv_det = 1.0 / det

    # 计算伴随矩阵
    adj = [
        [
            matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1],
            matrix[0][2] * matrix[2][1] - matrix[0][1] * matrix[2][2],
            matrix[0][1] * matrix[1][2] - matrix[0][2] * matrix[1][1]
        ],
        [
            matrix[1][2] * matrix[2][0] - matrix[1][0] * matrix[2][2],
            matrix[0][0] * matrix[2][2] - matrix[0][2] * matrix[2][0],
            matrix[0][2] * matrix[1][0] - matrix[0][0] * matrix[1][2]
        ],
        [
            matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0],
            matrix[0][1] * matrix[2][0] - matrix[0][0] * matrix[2][1],
            matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
        ]
    ]

    # 计算逆矩阵 = 伴随矩阵 / 行列式
    inverse = [[adj[i][j] * inv_det for j in range(3)] for i in range(3)]

    return inverse

def solve_least_squares(A, b):
    """使用最小二乘法求解 Ax = b"""
    # 计算 A^T * A 和 A^T * b
    A_T = matrix_transpose(A)
    ATA = matrix_multiply(A_T, A)
    ATb = matrix_multiply(A_T, b)

    # 求解 (A^T * A) * x = A^T * b
    # 这里使用求逆矩阵的方法
    ATA_inv = matrix_inverse_3x3(ATA)
    x = matrix_multiply(ATA_inv, ATb)

    return x

def print_matrix(matrix, name="矩阵"):
    """打印矩阵"""
    print(f"{name}:")
    for row in matrix:
        print("  [" + ", ".join(f"{val:.6f}" for val in row) + "]")

# 构建矩阵A: 每行是[u, v, 1]
A = []
world_x = []
world_y = []

for i in range(len(img_pts)):
    u, v = img_pts[i]
    A.append([u, v, 1])

    x, y = world_pts[i]
    world_x.append([x])
    world_y.append([y])

print("构建的矩阵A:")
for row in A:
    print(f"  {row}")

print("\n世界坐标X向量:")
print(f"  {world_x}")

print("\n世界坐标Y向量:")
print(f"  {world_y}")

# 求解x坐标的变换参数
print("\n求解X坐标的变换参数...")
params_x = solve_least_squares(A, world_x)
print(f"参数 [a, b, c] = [{params_x[0][0]:.9f}, {params_x[1][0]:.9f}, {params_x[2][0]:.9f}]")

# 求解y坐标的变换参数
print("\n求解Y坐标的变换参数...")
params_y = solve_least_squares(A, world_y)
print(f"参数 [d, e, f] = [{params_y[0][0]:.9f}, {params_y[1][0]:.9f}, {params_y[2][0]:.9f}]")

# 提取参数
a, b, c = params_x[0][0], params_x[1][0], params_x[2][0]
d, e, f = params_y[0][0], params_y[1][0], params_y[2][0]

print("\n仿射变换参数:")
print(f"a = {a:.9f}")
print(f"b = {b:.9f}")
print(f"c = {c:.9f}")
print(f"d = {d:.9f}")
print(f"e = {e:.9f}")
print(f"f = {f:.9f}")

# 定义仿射变换函数
def pixel_to_world(u, v):
    """将像素坐标(u,v)转换为世界坐标(x,y)"""
    x = a * u + b * v + c
    y = d * u + e * v + f
    return x, y



display_mode="lcd"
if display_mode=="lcd":
    DISPLAY_WIDTH = ALIGN_UP(640, 16)
    DISPLAY_HEIGHT = 480
else:
    DISPLAY_WIDTH = ALIGN_UP(1920, 16)
    DISPLAY_HEIGHT = 1080

OUT_RGB888P_WIDTH = ALIGN_UP(640, 16)
OUT_RGB888P_HEIGH = 480

# 颜色盘
color_four = [(255, 220, 20, 60), (255, 119, 11, 32), (255, 0, 0, 142), (255, 0, 0, 230),
        (255, 106, 0, 228), (255, 0, 60, 100), (255, 0, 80, 100), (255, 0, 0, 70),
        (255, 0, 0, 192), (255, 250, 170, 30), (255, 100, 170, 30), (255, 220, 220, 0),
        (255, 175, 116, 175), (255, 250, 0, 30), (255, 165, 42, 42), (255, 255, 77, 255),
        (255, 0, 226, 252), (255, 182, 182, 255), (255, 0, 82, 0), (255, 120, 166, 157),
        (255, 110, 76, 0), (255, 174, 57, 255), (255, 199, 100, 0), (255, 72, 0, 118),
        (255, 255, 179, 240), (255, 0, 125, 92), (255, 209, 0, 151), (255, 188, 208, 182),
        (255, 0, 220, 176), (255, 255, 99, 164), (255, 92, 0, 73), (255, 133, 129, 255),
        (255, 78, 180, 255), (255, 0, 228, 0), (255, 174, 255, 243), (255, 45, 89, 255),
        (255, 134, 134, 103), (255, 145, 148, 174), (255, 255, 208, 186),
        (255, 197, 226, 255), (255, 171, 134, 1), (255, 109, 63, 54), (255, 207, 138, 255),
        (255, 151, 0, 95), (255, 9, 80, 61), (255, 84, 105, 51), (255, 74, 65, 105),
        (255, 166, 196, 102), (255, 208, 195, 210), (255, 255, 109, 65), (255, 0, 143, 149),
        (255, 179, 0, 194), (255, 209, 99, 106), (255, 5, 121, 0), (255, 227, 255, 205),
        (255, 147, 186, 208), (255, 153, 69, 1), (255, 3, 95, 161), (255, 163, 255, 0),
        (255, 119, 0, 170), (255, 0, 182, 199), (255, 0, 165, 120), (255, 183, 130, 88),
        (255, 95, 32, 0), (255, 130, 114, 135), (255, 110, 129, 133), (255, 166, 74, 118),
        (255, 219, 142, 185), (255, 79, 210, 114), (255, 178, 90, 62), (255, 65, 70, 15),
        (255, 127, 167, 115), (255, 59, 105, 106), (255, 142, 108, 45), (255, 196, 172, 0),
        (255, 95, 54, 80), (255, 128, 76, 255), (255, 201, 57, 1), (255, 246, 0, 122),
        (255, 191, 162, 208)]

root_path="/data/"
config_path=root_path+"deploy_config.json"
deploy_conf={}
debug_mode=1

class ScopedTiming:
    def __init__(self, info="", enable_profile=True):
        self.info = info
        self.enable_profile = enable_profile

    def __enter__(self):
        if self.enable_profile:
            self.start_time = time.time_ns()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.enable_profile:
            elapsed_time = time.time_ns() - self.start_time
            #print(f"{self.info} took {elapsed_time / 1000000:.2f} ms")

def read_deploy_config(config_path):
    # 打开JSON文件以进行读取deploy_config
    with open(config_path, 'r') as json_file:
        try:
            # 从文件中加载JSON数据
            config = ujson.load(json_file)

            # 打印数据（可根据需要执行其他操作）
            #print(config)
        except ValueError as e:
            print("JSON 解析错误:", e)
    return config



def detection():
    print("det_infer start")
    # 辅助函数：计算两个检测框的IOU（交并比），用于目标匹配
    def calculate_iou(box1, box2):
        """
        计算两个检测框的IOU
        box格式：(x1, y1, x2, y2)
        """
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2

        # 计算交集区域
        inter_x1 = max(x1_1, x1_2)
        inter_y1 = max(y1_1, y1_2)
        inter_x2 = min(x2_1, x2_2)
        inter_y2 = min(y2_1, y2_2)

        # 交集面积（无交集则为0）
        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
        if inter_area == 0:
            return 0.0

        # 计算两个框的面积
        box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)

        # IOU = 交集面积 / 并集面积
        iou = inter_area / (box1_area + box2_area - inter_area)
        return iou

    # 使用json读取内容初始化部署变量
    deploy_conf = read_deploy_config(config_path)
    kmodel_name = deploy_conf["kmodel_path"]
    labels = deploy_conf["categories"]
    confidence_threshold = deploy_conf["confidence_threshold"]
    nms_threshold = deploy_conf["nms_threshold"]
    img_size = deploy_conf["img_size"]
    num_classes = deploy_conf["num_classes"]
    nms_option = deploy_conf["nms_option"]
    model_type = deploy_conf["model_type"]
    if model_type == "AnchorBaseDet":
        anchors = deploy_conf["anchors"][0] + deploy_conf["anchors"][1] + deploy_conf["anchors"][2]
    kmodel_frame_size = img_size
    frame_size = [OUT_RGB888P_WIDTH, OUT_RGB888P_HEIGH]
    strides = [8, 16, 32]

    # 计算padding值（修复了right的计算错误）
    ori_w = OUT_RGB888P_WIDTH
    ori_h = OUT_RGB888P_HEIGH
    width = kmodel_frame_size[0]
    height = kmodel_frame_size[1]
    ratiow = float(width) / ori_w
    ratioh = float(height) / ori_h
    ratio = min(ratiow, ratioh)  # 简化原有的if-else逻辑
    new_w = int(ratio * ori_w)
    new_h = int(ratio * ori_h)
    dw = float(width - new_w) / 2
    dh = float(height - new_h) / 2
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))  # 修复：原代码是dw-0.1，导致padding不对称

    # init kpu and load kmodel
    kpu = nn.kpu()
    ai2d = nn.ai2d()
    kpu.load_kmodel(root_path + kmodel_name)
    ai2d.set_dtype(nn.ai2d_format.NCHW_FMT,
                   nn.ai2d_format.NCHW_FMT,
                   np.uint8, np.uint8)
    ai2d.set_pad_param(True, [0, 0, 0, 0, top, bottom, left, right], 0, [114, 114, 114])
    ai2d.set_resize_param(True, nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
    ai2d_builder = ai2d.build([1, 3, OUT_RGB888P_HEIGH, OUT_RGB888P_WIDTH], [1, 3, height, width])

    # 初始化并配置sensor
    sensor = Sensor()
    sensor.reset()
    # 设置镜像
    sensor.set_hmirror(False)
    # 设置翻转
    sensor.set_vflip(False)
    # 通道0直接给到显示VO，格式为YUV420
    sensor.set_framesize(width=DISPLAY_WIDTH, height=DISPLAY_HEIGHT)
    sensor.set_pixformat(PIXEL_FORMAT_YUV_SEMIPLANAR_420)
    # 通道2给到AI做算法处理，格式为RGB888
    sensor.set_framesize(width=OUT_RGB888P_WIDTH, height=OUT_RGB888P_HEIGH, chn=CAM_CHN_ID_2)
    sensor.set_pixformat(PIXEL_FORMAT_RGB_888_PLANAR, chn=CAM_CHN_ID_2)
    # 绑定通道0的输出到vo
    sensor_bind_info = sensor.bind_info(x=0, y=0, chn=CAM_CHN_ID_0)
    Display.bind_layer(**sensor_bind_info, layer=Display.LAYER_VIDEO1)
    if display_mode == "lcd":
        # 设置为ST7701显示，默认800x480
        Display.init(Display.ST7701, to_ide=True)
    else:
        # 设置为LT9611显示，默认1920x1080
        Display.init(Display.LT9611, to_ide=True)

    # 创建OSD图像
    osd_img = image.Image(DISPLAY_WIDTH, DISPLAY_HEIGHT, image.ARGB8888)
    # 初始化目标跟踪字典：存储每个目标的历史数据
    # 键：目标唯一标识（标签+序号），值：{
    #   "label": 标签名,
    #   "color": 绘制颜色,
    #   "score": 最新置信度,
    #   "history": 最近3帧的坐标列表 [(x1, y1, w, h), ...],
    #   "no_match_count": 未匹配帧数（用于清理消失的目标）
    # }
    tracked_targets = {}
    target_id_counter = 0  # 目标唯一ID计数器
    IOU_THRESHOLD = 0.3  # IOU匹配阈值，可根据需求调整
    MAX_HISTORY_FRAMES = 3  # 平滑的帧数（原3帧）
    MAX_NO_MATCH_FRAMES = 2  # 超过该帧数未匹配则移除目标

    try:
        # media初始化
        MediaManager.init()
        # 启动sensor
        sensor.run()
        rgb888p_img = None
        ai2d_input_tensor = None
        data = np.ones((1, 3, width, height), dtype=np.uint8)
        ai2d_output_tensor = nn.from_numpy(data)

        while True:
            with ScopedTiming("total", debug_mode > 0):
                rgb888p_img = sensor.snapshot(chn=CAM_CHN_ID_2)
                # for rgb888planar
                if rgb888p_img.format() == image.RGBP888:
                    ai2d_input = rgb888p_img.to_numpy_ref()
                    ai2d_input_tensor = nn.from_numpy(ai2d_input)
                    ai2d_builder.run(ai2d_input_tensor, ai2d_output_tensor)

                    # set input
                    kpu.set_input_tensor(0, ai2d_output_tensor)
                    # run kmodel
                    kpu.run()
                    # get output
                    results = []
                    for i in range(kpu.outputs_size()):
                        out_data = kpu.get_output_tensor(i)
                        result = out_data.to_numpy()
                        result = result.reshape((result.shape[0] * result.shape[1] * result.shape[2] * result.shape[3]))
                        del out_data
                        results.append(result)
                    # 减少gc调用频率，提升性能（原代码每次循环都调用，过于频繁）

                    # postprocess
                    det_boxes = []
                    if model_type == "AnchorBaseDet":
                        det_boxes = aicube.anchorbasedet_post_process(results[0], results[1], results[2],
                                                                       kmodel_frame_size, frame_size, strides,
                                                                       num_classes, confidence_threshold, nms_threshold,
                                                                       anchors, nms_option)
                    elif model_type == "GFLDet":
                        det_boxes = aicube.gfldet_post_process(results[0], results[1], results[2],
                                                               kmodel_frame_size, frame_size, strides,
                                                               num_classes, confidence_threshold, nms_threshold,
                                                               nms_option)
                    else:
                        det_boxes = aicube.anchorfreedet_post_process(results[0], results[1], results[2],
                                                                      kmodel_frame_size, frame_size, strides,
                                                                      num_classes, confidence_threshold, nms_threshold,
                                                                      nms_option)

                    # 清空OSD图像
                    osd_img.clear()

                    # 步骤1：处理当前检测到的目标，转换为显示坐标
                    current_detections = []
                    for det_box in det_boxes:
                        label_idx, score, x1, y1, x2, y2 = det_box[0], det_box[1], det_box[2], det_box[3], det_box[4], det_box[5]
                        label = labels[label_idx]
                        # 转换为显示坐标
                        display_x1 = int(x1 * DISPLAY_WIDTH // OUT_RGB888P_WIDTH)
                        display_y1 = int(y1 * DISPLAY_HEIGHT // OUT_RGB888P_HEIGH)
                        display_w = int((x2 - x1) * DISPLAY_WIDTH // OUT_RGB888P_WIDTH)
                        display_h = int((y2 - y1) * DISPLAY_HEIGHT // OUT_RGB888P_HEIGH)
                        current_detections.append({
                            "label": label,
                            "score": score,
                            "box": (display_x1, display_y1, display_w, display_h),
                            "raw_box": (x1, y1, x2, y2)  # 原始检测框，用于IOU匹配
                        })

                    # 步骤2：更新目标跟踪字典（IOU匹配+历史坐标更新）
                    # 1. 标记所有现有目标为未匹配
                    for target_id in tracked_targets:
                        tracked_targets[target_id]["no_match_count"] += 1

                    # 2. 对当前每个检测结果，匹配现有目标
                    matched_target_ids = set()
                    for det in current_detections:
                        det_label = det["label"]
                        det_box = (det["raw_box"][0], det["raw_box"][1], det["raw_box"][2], det["raw_box"][3])
                        det_display_box = det["box"]
                        det_score = det["score"]

                        # 寻找同标签且IOU最高的未匹配目标
                        best_iou = 0.0
                        best_target_id = None
                        for target_id, target_data in tracked_targets.items():
                            if target_id in matched_target_ids:
                                continue
                            if target_data["label"] != det_label:
                                continue
                            # 取目标上一帧的原始框（历史中最后一个的原始框，这里简化为用显示框的x1,y1,x1+w,y1+h）
                            target_last_box = target_data["history"][-1]
                            target_raw_box = (
                                target_last_box[0] * OUT_RGB888P_WIDTH // DISPLAY_WIDTH,
                                target_last_box[1] * OUT_RGB888P_HEIGH // DISPLAY_HEIGHT,
                                (target_last_box[0] + target_last_box[2]) * OUT_RGB888P_WIDTH // DISPLAY_WIDTH,
                                (target_last_box[1] + target_last_box[3]) * OUT_RGB888P_HEIGH // DISPLAY_HEIGHT
                            )
                            iou = calculate_iou(det_box, target_raw_box)
                            if iou > best_iou and iou > IOU_THRESHOLD:
                                best_iou = iou
                                best_target_id = target_id

                        if best_target_id is not None:
                            # 匹配成功：更新目标数据
                            target_data = tracked_targets[best_target_id]
                            target_data["history"].append(det_display_box)
                            # 只保留最近MAX_HISTORY_FRAMES帧
                            if len(target_data["history"]) > MAX_HISTORY_FRAMES:
                                target_data["history"].pop(0)
                            target_data["score"] = det_score
                            target_data["no_match_count"] = 0  # 重置未匹配计数
                            matched_target_ids.add(best_target_id)
                        else:
                            # 匹配失败：新增目标
                            # 分配颜色（和原逻辑一致：nq-红，li-绿，ja-蓝）
                            if det_label == "nq":
                                color = (255, 0, 0)
                            elif det_label == "li":
                                color = (0, 255, 0)
                            elif det_label == "ja":
                                color = (0, 0, 255)
                            else:
                                color = (255, 255, 255)  # 默认白色
                            # 新增目标到跟踪字典
                            tracked_targets[target_id_counter] = {
                                "label": det_label,
                                "color": color,
                                "score": det_score,
                                "history": [det_display_box],  # 初始化历史列表
                                "no_match_count": 0
                            }
                            matched_target_ids.add(target_id_counter)
                            target_id_counter += 1

                    # 3. 清理超过阈值的未匹配目标
                    targets_to_remove = []
                    for target_id, target_data in tracked_targets.items():
                        if target_data["no_match_count"] > MAX_NO_MATCH_FRAMES:
                            targets_to_remove.append(target_id)
                    for target_id in targets_to_remove:
                        del tracked_targets[target_id]

                    # 步骤3：绘制目标（取历史坐标的平均值，平滑显示）
                    for target_id, target_data in tracked_targets.items():
                        label = target_data["label"]
                        color = target_data["color"]
                        score = target_data["score"]
                        history = target_data["history"]

                        # 计算历史坐标的平均值（平滑）
                        avg_x1 = int(sum([box[0] for box in history]) / len(history))
                        avg_y1 = int(sum([box[1] for box in history]) / len(history))
                        avg_w = int(sum([box[2] for box in history]) / len(history))
                        avg_h = int(sum([box[3] for box in history]) / len(history))

                        # 绘制矩形
                        osd_img.draw_rectangle(avg_x1, avg_y1, avg_w, avg_h, color=color)
                        # 绘制十字准星
                        center_x = avg_x1 + int(avg_w / 2)
                        center_y = avg_y1 + int(avg_h / 2)
                        osd_img.draw_cross(center_x, center_y, color=color)
                        # 透射变换计算
                        target_pixel = (center_x, center_y)
                        world_coord = pixel_to_world(*target_pixel)
                        print(f"原坐标为{target_pixel},透射变换后为{world_coord}")
                        # 绘制标签和置信度
                        osd_img.draw_string_advanced(avg_x1, avg_y1 - 50, 32, f"{label} {round(score, 2)}", color=color)

                    # 显示OSD图像
                    Display.show_image(osd_img, 0, 0, Display.LAYER_OSD3)
                    # 每几帧调用一次gc，提升性能
                    if target_id_counter % 10 == 0:
                        gc.collect()

                # 释放当前帧图像
                rgb888p_img = None
    except Exception as e:
        print(f"An error occurred during buffer used: {e}")
    finally:
        os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
        del ai2d_input_tensor
        del ai2d_output_tensor
        # 停止摄像头输出
        sensor.stop()
        # 去初始化显示设备
        Display.deinit()
        # 释放媒体缓冲区
        MediaManager.deinit()
        gc.collect()
        time.sleep(1)
        nn.shrink_memory_pool()
    print("det_infer end")
    return 0


if __name__=="__main__":
    flag=1
    # 计算目标点(136, 41)的世界坐标
    target_pixel = (136, 41)
    world_coord = pixel_to_world(*target_pixel)
    print(f"\n目标点像素坐标{target_pixel}的世界坐标:")
    print(f"x = {world_coord[0]:.5f}")
    print(f"y = {world_coord[1]:.5f}")
    detection()
