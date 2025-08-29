import numpy as np
import cv2
import sys
import os
import onnxruntime as ort
from blazebase import resize_pad, denormalize_detections
from blazeface import BlazeFace
from visualization import draw_detections

class ONNXBlazeFaceDetector:
    """ONNX版本的BlazeFace检测器"""
    
    def __init__(self, onnx_path, anchors_path, back_model=False):
        # 加载ONNX模型
        self.session = ort.InferenceSession(onnx_path)
        self.input_name = self.session.get_inputs()[0].name
        
        # 加载anchors
        self.anchors = np.load(anchors_path)
        
        # 设置参数（与PyTorch版本保持一致）
        self.back_model = back_model
        if back_model:
            self.input_size = 256
            self.min_score_thresh = 0.65
        else:
            self.input_size = 128
            self.min_score_thresh = 0.75
        
        self.min_suppression_threshold = 0.3
        self.score_clipping_thresh = 100.0
        
        print(f"✅ ONNX模型加载成功: {onnx_path}")
        print(f"输入尺寸: {self.input_size}x{self.input_size}")
    
    def predict_on_image(self, img):
        """使用ONNX模型进行预测"""
        # 预处理：转换为正确的格式和归一化
        if len(img.shape) == 3:
            # (H, W, C) -> (1, C, H, W)
            input_tensor = img.transpose(2, 0, 1).astype(np.float32)
            input_tensor = input_tensor / 255.0  # 归一化到[0,1]
            input_tensor = np.expand_dims(input_tensor, axis=0)
        else:
            input_tensor = img.astype(np.float32) / 255.0
        
        # ONNX推理
        outputs = self.session.run(None, {self.input_name: input_tensor})
        
        # 后处理
        detections = self._onnx_to_detections(outputs[0], outputs[1])
        
        return detections
    
    def _onnx_to_detections(self, raw_boxes, raw_scores):
        """将ONNX输出转换为检测结果"""
        # 重新整形输出
        raw_boxes = raw_boxes.reshape(-1, 16)      # (896, 16)
        raw_scores = raw_scores.reshape(-1, 1)     # (896, 1)
        
        # 解码边界框
        detection_boxes = self._decode_boxes(raw_boxes)
        
        # 处理置信度
        clipped_scores = np.clip(raw_scores, -self.score_clipping_thresh, self.score_clipping_thresh)
        detection_scores = 1.0 / (1.0 + np.exp(-clipped_scores.flatten()))
        
        # 置信度过滤
        mask = detection_scores >= self.min_score_thresh
        
        if np.any(mask):
            filtered_boxes = detection_boxes[mask]
            filtered_scores = detection_scores[mask].reshape(-1, 1)
            detections = np.concatenate([filtered_boxes, filtered_scores], axis=1)
            
            # 简化的NMS处理
            final_detections = self._weighted_nms(detections)
        else:
            final_detections = np.empty((0, 17))
        
        return final_detections
    
    def _decode_boxes(self, raw_boxes):
        """解码边界框"""
        boxes = np.zeros_like(raw_boxes)
        
        # 根据模型类型选择scale
        if self.back_model:
            scale = 256.0
        else:
            scale = 128.0
        
        # 解码中心点和尺寸
        x_center = raw_boxes[:, 0] / scale * self.anchors[:, 2] + self.anchors[:, 0]
        y_center = raw_boxes[:, 1] / scale * self.anchors[:, 3] + self.anchors[:, 1]
        w = raw_boxes[:, 2] / scale * self.anchors[:, 2]
        h = raw_boxes[:, 3] / scale * self.anchors[:, 3]
        
        # 转换为边界框格式
        boxes[:, 0] = y_center - h / 2  # ymin
        boxes[:, 1] = x_center - w / 2  # xmin
        boxes[:, 2] = y_center + h / 2  # ymax
        boxes[:, 3] = x_center + w / 2  # xmax
        
        # 解码关键点
        for k in range(6):
            offset = 4 + k * 2
            keypoint_x = raw_boxes[:, offset] / scale * self.anchors[:, 2] + self.anchors[:, 0]
            keypoint_y = raw_boxes[:, offset + 1] / scale * self.anchors[:, 3] + self.anchors[:, 1]
            boxes[:, offset] = keypoint_x
            boxes[:, offset + 1] = keypoint_y
        
        return boxes
    
    def _weighted_nms(self, detections):
        """简化的加权非极大值抑制"""
        if len(detections) == 0:
            return detections
        
        # 按置信度排序
        indices = np.argsort(detections[:, 16])[::-1]
        detections = detections[indices]
        
        keep = []
        while len(detections) > 0:
            # 取置信度最高的
            current = detections[0]
            keep.append(current)
            
            if len(detections) == 1:
                break
            
            # 计算IOU
            ious = self._compute_iou(current[:4], detections[1:, :4])
            
            # 移除重叠度高的检测
            mask = ious <= self.min_suppression_threshold
            detections = detections[1:][mask]
        
        return np.array(keep) if keep else np.empty((0, 17))
    
    def _compute_iou(self, box1, boxes):
        """计算IOU"""
        # 计算交集
        x1 = np.maximum(box1[1], boxes[:, 1])
        y1 = np.maximum(box1[0], boxes[:, 0])
        x2 = np.minimum(box1[3], boxes[:, 3])
        y2 = np.minimum(box1[2], boxes[:, 2])
        
        intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        
        # 计算面积
        area1 = (box1[3] - box1[1]) * (box1[2] - box1[0])
        area2 = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
        
        # 计算IOU
        union = area1 + area2 - intersection
        iou = intersection / np.maximum(union, 1e-8)
        
        return iou

def process_image_with_display(image_path, detector):
    """处理图片并显示结果"""
    
    # 检查图片是否存在
    if not os.path.exists(image_path):
        print(f"错误：找不到图片文件 {image_path}")
        return
    
    # 读取图片
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"错误：无法读取图片 {image_path}")
        return
    
    print(f"成功读取图片：{image_path}")
    print(f"图片尺寸：{frame.shape[1]}x{frame.shape[0]}")
    
    # 图像预处理 - 转换颜色通道顺序
    frame_rgb = np.ascontiguousarray(frame[:,:,::-1])  # BGR -> RGB
    
    # 调整图像大小并添加填充
    img1, img2, scale, pad = resize_pad(frame_rgb)
    
    # 根据检测器类型选择输入
    if detector.back_model:
        input_img = img1
    else:
        input_img = img2
    
    # 人脸检测
    print("正在进行人脸检测...")
    normalized_face_detections = detector.predict_on_image(input_img)
    
    # 将检测结果反归一化到原图坐标
    if len(normalized_face_detections) > 0:
        # 转换为torch tensor格式以使用现有的denormalize函数
        import torch
        face_detections_tensor = torch.from_numpy(normalized_face_detections)
        face_detections = denormalize_detections(face_detections_tensor, scale, pad)
        face_detections = face_detections.numpy()
    else:
        face_detections = np.empty((0, 17))
    
    print(f"检测到 {len(face_detections)} 个人脸")
    
    # 显示检测结果信息
    for i, detection in enumerate(face_detections):
        confidence = detection[16]
        bbox = detection[:4]
        print(f"人脸 {i+1}: 置信度={confidence:.4f}, 边界框=[{bbox[0]:.3f}, {bbox[1]:.3f}, {bbox[2]:.3f}, {bbox[3]:.3f}]")
    
    # 绘制检测框
    result_frame = frame_rgb.copy()
    if len(face_detections) > 0:
        draw_detections(result_frame, torch.from_numpy(face_detections))
    
    # 创建显示窗口
    window_name = f'ONNX Face Detection - {len(face_detections)} 个人脸'
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    
    # 显示结果（注意：需要将RGB转回BGR用于cv2显示）
    display_frame = result_frame[:,:,::-1]  # RGB -> BGR
    cv2.imshow(window_name, display_frame)
    
    print("\n=== 操作说明 ===")
    print("- 按任意键退出")
    print("- 关闭窗口退出")
    
    # 等待用户操作
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    print("程序结束")

def main():
    """主函数"""
    
    # 检查命令行参数
    if len(sys.argv) < 2:
        print("用法: python demo_onnx_face_image.py <图片路径> [onnx模型路径]")
        print("示例: python demo_onnx_face_image.py test.jpg")
        print("示例: python demo_onnx_face_image.py test.jpg blazeface_front.onnx")
        return
    
    image_path = sys.argv[1]
    
    # ONNX模型路径
    if len(sys.argv) > 2:
        onnx_model_path = sys.argv[2]
    else:
        onnx_model_path = "blazeface_front.onnx"  # 默认模型
    
    # 确定是否使用back model
    back_model = "back" in onnx_model_path.lower()
    
    # anchors路径
    if back_model:
        anchors_path = "anchors_face_back.npy"
    else:
        anchors_path = "anchors_face.npy"
    
    try:
        # 初始化ONNX检测器
        detector = ONNXBlazeFaceDetector(
            onnx_path=onnx_model_path,
            anchors_path=anchors_path,
            back_model=back_model
        )
        
        # 处理图片并显示
        process_image_with_display(image_path, detector)
        
    except FileNotFoundError as e:
        print(f"❌ 文件未找到: {e}")
        print("请确保以下文件存在:")
        print(f"  - ONNX模型: {onnx_model_path}")
        print(f"  - Anchors文件: {anchors_path}")
        print(f"  - 图片文件: {image_path}")
    except Exception as e:
        print(f"❌ 运行错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()