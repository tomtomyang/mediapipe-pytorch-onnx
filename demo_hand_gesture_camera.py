"""
Hand Gesture Recognition Demo with Camera
带手势识别的手部追踪演示程序
基于 demo_hand_camera.py 扩展，集成了手势识别功能
"""

import numpy as np
import torch
import cv2
import sys

from blazebase import resize_pad, denormalize_detections
from blazepalm import BlazePalm
from blazehand_landmark import BlazeHandLandmark
from visualization import draw_detections, draw_landmarks, draw_roi, HAND_CONNECTIONS
from gesture_recognizer import create_gesture_recognizer, GestureCategory

# 设备配置
gpu = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.set_grad_enabled(False)

# 初始化手掌检测器
palm_detector = BlazePalm().to(gpu)
palm_detector.load_weights("blazepalm.pth")
palm_detector.load_anchors("anchors_palm.npy")
palm_detector.min_score_thresh = .75

# 初始化手部关键点检测器
hand_regressor = BlazeHandLandmark().to(gpu)
hand_regressor.load_weights("blazehand_landmark.pth")

# 初始化手势识别器
gesture_recognizer = create_gesture_recognizer(min_confidence=0.65)

# 窗口设置
WINDOW = 'Hand Gesture Recognition'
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
print("手势识别演示程序")
print("=" * 60)
print("支持的手势:")
print("  ✊ Closed_Fist  - 拳头")
print("  ✋ Open_Palm    - 张开手掌")
print("  👆 Pointing_Up  - 指向上")
print("  👎 Thumb_Down   - 踩")
print("  👍 Thumb_Up     - 点赞")
print("  ✌️  Victory      - 胜利手势")
print("  🤟 ILoveYou     - 我爱你")
print("  👌 OK           - OK手势")
print("  🤘 Rock         - 摇滚手势")
print("  ☮️  Peace        - 和平手势")
print("=" * 60)
print("按 ESC 键退出")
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

    # 提取手部 ROI 并检测关键点
    xc, yc, scale, theta = palm_detector.detection2roi(palm_detections.cpu())
    img, affine2, box2 = hand_regressor.extract_roi(frame, xc, yc, theta, scale)
    flags2, handed2, normalized_landmarks2 = hand_regressor(img.to(gpu))
    landmarks2 = hand_regressor.denormalize_landmarks(normalized_landmarks2.cpu(), affine2)

    # 处理每只检测到的手
    for i in range(len(flags2)):
        landmark, flag, hand_label = landmarks2[i], flags2[i], handed2[i]
        
        if flag > 0.5:
            # 识别手势
            gesture_result = gesture_recognizer.recognize(
                landmark, 
                hand_label,
                flag
            )
            
            if gesture_result:
                # 绘制手部关键点
                draw_landmarks(frame, landmark[:, :2], HAND_CONNECTIONS, size=2)
                
                # 准备显示信息
                gesture_name = gesture_result.gesture.value
                hand_type = gesture_result.handedness
                gesture_confidence = gesture_result.confidence
                
                # 文字位置（在手腕上方）
                text_x = int(landmark[0, 0])
                text_y = int(landmark[0, 1]) - 50
                
                # 显示手势名称
                gesture_text = f"{gesture_name}"
                hand_text = f"{hand_type}"
                conf_text = f"Conf: {gesture_confidence:.2f}"
                
                # 根据手势选择颜色
                if gesture_result.gesture == GestureCategory.NONE:
                    text_color = (128, 128, 128)  # 灰色
                else:
                    # 右手黄色，左手青色
                    text_color = (0, 255, 255) if hand_label > 0.5 else (255, 255, 0)
                
                # 绘制手势名称（大字体）
                (text_width, text_height), baseline = cv2.getTextSize(
                    gesture_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
                )
                # 背景框
                cv2.rectangle(
                    frame, 
                    (text_x - 5, text_y - text_height - 5), 
                    (text_x + text_width + 5, text_y + baseline), 
                    (0, 0, 0), 
                    -1
                )
                # 文字
                cv2.putText(
                    frame, gesture_text, (text_x, text_y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2
                )
                
                # 绘制左右手信息（小字体）
                text_y += 25
                info_text = f"{hand_text} | {conf_text}"
                (info_width, info_height), info_baseline = cv2.getTextSize(
                    info_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                # 背景框
                cv2.rectangle(
                    frame, 
                    (text_x - 5, text_y - info_height - 5), 
                    (text_x + info_width + 5, text_y + info_baseline), 
                    (0, 0, 0), 
                    -1
                )
                # 文字
                cv2.putText(
                    frame, info_text, (text_x, text_y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1
                )

    # 绘制手部 ROI 和检测框
    draw_roi(frame, box2)
    draw_detections(frame, palm_detections)

    # 在屏幕左上角显示帮助信息
    help_text = "Press ESC to quit"
    cv2.putText(
        frame, help_text, (10, 30), 
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
    )
    
    # 显示FPS
    fps_text = f"Frame: {frame_ct}"
    cv2.putText(
        frame, fps_text, (10, 60), 
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
    )

    # 显示图像
    cv2.imshow(WINDOW, frame[:, :, ::-1])

    # 读取下一帧
    hasFrame, frame = capture.read()
    key = cv2.waitKey(1)
    
    # ESC 键退出
    if key == 27:
        break

# 清理资源
capture.release()
cv2.destroyAllWindows()
print("\n程序已退出")

