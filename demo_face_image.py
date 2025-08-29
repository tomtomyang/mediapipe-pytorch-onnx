import numpy as np
import torch
import cv2
import sys
import os

from blazebase import resize_pad, denormalize_detections
from blazeface import BlazeFace
from visualization import draw_detections

# 设置设备
gpu = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.set_grad_enabled(False)

# 是否使用后置人脸检测模型（更准确但稍慢）
back_detector = False

# 配置选项
AUTO_SAVE = True        # 是否自动保存结果图片
SHOW_RESULT = True      # 是否显示结果

# 初始化人脸检测器
face_detector = BlazeFace(back_model=back_detector).to(gpu)
if back_detector:
    face_detector.load_weights("blazefaceback.pth")
    face_detector.load_anchors("anchors_face_back.npy")
else:
    face_detector.load_weights("blazeface.pth")
    face_detector.load_anchors("anchors_face.npy")

# 设置默认图片路径
DEFAULT_IMAGE = "test-mediapipe-face.png"  # 你可以修改这个路径

def process_image(image_path):
    """处理单张图片的人脸检测"""
    
    # 检查图片是否存在
    if not os.path.exists(image_path):
        print(f"错误：找不到图片文件 {image_path}")
        return None
    
    # 读取图片
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"错误：无法读取图片 {image_path}")
        return None
    
    print(f"成功读取图片：{image_path}")
    print(f"图片尺寸：{frame.shape[1]}x{frame.shape[0]}")
    
    # 图像预处理 - 转换颜色通道顺序
    frame = np.ascontiguousarray(frame[:,:,::-1])  # BGR -> RGB
    
    # 调整图像大小并添加填充
    img1, img2, scale, pad = resize_pad(frame)
    
    # 人脸检测
    if back_detector:
        normalized_face_detections = face_detector.predict_on_image(img1)
    else:
        normalized_face_detections = face_detector.predict_on_image(img2)
    
    # 将检测结果反归一化到原图坐标
    face_detections = denormalize_detections(normalized_face_detections, scale, pad)
    
    print(f"检测到 {len(face_detections)} 个人脸")
    
    # 绘制人脸检测框
    result_frame = frame.copy()
    draw_detections(result_frame, face_detections)
    
    return result_frame, len(face_detections), image_path

def main():
    """主函数"""
    
    # 获取输入图片路径
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        image_path = DEFAULT_IMAGE
        print(f"未指定图片路径，使用默认路径：{image_path}")
        print("用法：python demo_face_image.py <图片路径>")
    
    # 处理图片
    result = process_image(image_path)
    
    if result is None:
        print("处理失败！")
        return
    
    result_frame, face_count, original_path = result
    
    # 转换为BGR格式用于显示和保存
    display_frame = result_frame[:,:,::-1]  # RGB -> BGR
    
    # 自动保存结果
    if AUTO_SAVE:
        base_name = os.path.splitext(os.path.basename(original_path))[0]
        output_path = f"{base_name}_face_detection.jpg"
        cv2.imwrite(output_path, display_frame)
        print(f"结果已自动保存为：{output_path}")
    
    # 显示结果（等待用户关闭窗口）
    if SHOW_RESULT:
        window_name = f'Face Detection - 检测到 {face_count} 个人脸'
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        cv2.imshow(window_name, display_frame)
        
        print("\n显示结果窗口")
        print("操作说明：")
        print("- 关闭窗口或按任意键退出程序")
        
        # 等待用户关闭窗口或按键
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    print("程序结束")

if __name__ == "__main__":
    main()