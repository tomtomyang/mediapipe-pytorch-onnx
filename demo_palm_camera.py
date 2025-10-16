"""
Hand Palm Detection Demo with Camera
只使用 BlazePalm 的手掌检测演示程序

使用 draw_detections 函数绘制检测结果，与 demo.py 保持一致。

显示内容：
- 蓝色边界框：手掌检测区域
- 红色圆点：7个手掌关键点（不连接）

BlazePalm 输出的7个关键点（都在手掌内）：
    0: 手腕中心 (Wrist)
    1: 食指根部 (Index MCP - 掌指关节)
    2: 中指根部 (Middle MCP - 掌指关节)
    3: 无名指根部 (Ring MCP - 掌指关节)
    4: 小指根部 (Pinky MCP - 掌指关节)
    5: 拇指根部 (Thumb CMC/base - 腕掌关节)
    6: 拇指掌指关节 (Thumb MCP - 第一关节)
    
注意：拇指有2个点，其他手指各1个点，没有指尖
"""

import numpy as np
import torch
import cv2
import sys

from blazebase import resize_pad, denormalize_detections
from blazepalm import BlazePalm
from visualization import draw_detections

# 设备配置
gpu = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.set_grad_enabled(False)

# 调试模式：设置为 True 可以打印检测信息
DEBUG_MODE = False  # 开启调试模式查看关键点位置

# 初始化手掌检测器
palm_detector = BlazePalm().to(gpu)
palm_detector.load_weights("blazepalm.pth")
palm_detector.load_anchors("anchors_palm.npy")
palm_detector.min_score_thresh = .75  # 检测阈值

# 窗口设置
WINDOW = 'Palm Detection (BlazePalm only)'
cv2.namedWindow(WINDOW)

# 摄像头设置
if len(sys.argv) > 1:
    capture = cv2.VideoCapture(sys.argv[1])
    mirror_img = False
else:
    capture = cv2.VideoCapture(0)
    mirror_img = True

if capture.isOpened():
    hasFrame, frame = capture.read()
    frame_ct = 0
else:
    hasFrame = False

print("=" * 60)
print("BlazePalm 手掌检测演示程序")
print("=" * 60)
print("功能：")
print("  - 检测手掌位置（红色边界框）")
print("  - 显示7个手掌关键点（蓝色圆点）")
print("  - 支持多手检测")
print("=" * 60)
print("说明：")
print("  使用 draw_detections 绘制，与 demo.py 一致")
print("  关键点不连接，仅显示位置")
print("=" * 60)
print("按 ESC 键退出")
print("按 S 键保存当前帧")
print("=" * 60)

# 主循环
while hasFrame:
    frame_ct += 1

    # 图像预处理
    if mirror_img:
        frame = np.ascontiguousarray(frame[:, ::-1, ::-1])
    else:
        frame = np.ascontiguousarray(frame[:, :, ::-1])

    # 调整图像大小
    img1, img2, scale, pad = resize_pad(frame)

    # 检测手掌
    normalized_palm_detections = palm_detector.predict_on_image(img1)
    palm_detections = denormalize_detections(normalized_palm_detections, scale, pad)

    # 处理检测结果
    num_detections = palm_detections.shape[0]
    
    # 调试输出
    if DEBUG_MODE and num_detections > 0:
        detection = palm_detections[0]
        print(f"\n=== 检测信息 ===")
        print(f"检测向量长度: {detection.shape[0]}")
        print(f"边界框: ymin={detection[0]:.1f}, xmin={detection[1]:.1f}, ymax={detection[2]:.1f}, xmax={detection[3]:.1f}")
        print(f"置信度: {detection[18]:.3f}")
        print(f"关键点坐标 (x, y):")
        keypoints = detection[4:18].reshape(-1, 2)
        for kp_idx, (kp_x, kp_y) in enumerate(keypoints):
            print(f"  {kp_idx}: ({kp_x:.1f}, {kp_y:.1f})")
    
    # 使用 draw_detections 绘制检测结果（与 demo.py 相同）
    # 这会绘制边界框和关键点，但不会连接关键点
    draw_detections(frame, palm_detections)
    
    # 在每个关键点旁边绘制编号
    if num_detections > 0:
        for i in range(num_detections):
            detection = palm_detections[i]
            keypoints = detection[4:18].reshape(-1, 2)  # 提取7个关键点
            
            for kp_idx, (kp_x, kp_y) in enumerate(keypoints):
                # 绘制白色编号文字
                cv2.putText(
                    frame,
                    str(kp_idx),
                    (int(kp_x) + 8, int(kp_y) + 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),  # 白色
                    2  # 粗体
                )

    # 在屏幕左上角显示信息
    info_y = 30
    
    # 显示检测到的手掌数量
    cv2.putText(
        frame,
        f"Palms detected: {num_detections}",
        (10, info_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )
    
    # 显示帧数
    info_y += 30
    cv2.putText(
        frame,
        f"Frame: {frame_ct}",
        (10, info_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1
    )
    
    # 显示帮助信息
    info_y += 30
    cv2.putText(
        frame,
        "Press ESC to quit, S to save",
        (10, info_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 200, 200),
        1
    )
    
    # 显示说明（右上角）
    help_x = frame.shape[1] - 250
    help_y = 30
    help_texts = [
        "Detection:",
        "Blue box = Palm bbox",
        "Red dots = Keypoints",
        "White numbers = KP index",
        "",
        "7 Keypoints (0-6):",
        "0: Wrist",
        "1-4: Finger MCPs",
        "5-6: Thumb joints",
    ]
    
    for idx, text in enumerate(help_texts):
        cv2.putText(
            frame,
            text,
            (help_x, help_y + idx * 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1
        )

    # 显示图像
    cv2.imshow(WINDOW, frame[:, :, ::-1])

    # 读取下一帧
    hasFrame, frame = capture.read()
    key = cv2.waitKey(1)
    
    # 按键处理
    if key == 27:  # ESC 键退出
        break
    elif key == ord('s') or key == ord('S'):  # S 键保存
        filename = f'palm_detection_{frame_ct:04d}.jpg'
        cv2.imwrite(filename, frame[:, :, ::-1])
        print(f"已保存: {filename}")

# 清理资源
capture.release()
cv2.destroyAllWindows()
print("\n程序已退出")
print(f"总共处理了 {frame_ct} 帧")

