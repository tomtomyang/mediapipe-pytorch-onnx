"""
Hand Gesture Recognizer for MediaPipe PyTorch Implementation
基于 MediaPipe 官方思路的手势识别器 PyTorch 实现
参考：https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/vision/gesture_recognizer.py
"""

import numpy as np
import torch
from typing import List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum


class GestureCategory(Enum):
    """手势类别枚举（参照 MediaPipe 官方支持的手势）"""
    NONE = "None"
    CLOSED_FIST = "Closed_Fist"
    OPEN_PALM = "Open_Palm"
    POINTING_UP = "Pointing_Up"
    THUMB_DOWN = "Thumb_Down"
    THUMB_UP = "Thumb_Up"
    VICTORY = "Victory"
    I_LOVE_YOU = "ILoveYou"
    
    # 额外常用手势
    OK = "OK"
    ROCK = "Rock"
    PEACE = "Peace"


@dataclass
class GestureRecognitionResult:
    """手势识别结果"""
    gesture: GestureCategory
    confidence: float
    handedness: str  # "Left" or "Right"
    landmarks: np.ndarray


class HandGestureRecognizer:
    """
    手势识别器 - 基于21个手部关键点的几何特征
    
    MediaPipe 的实现思路：
    1. 提取关键点几何特征（角度、距离、比例）
    2. 使用规则方法判断简单手势
    3. 对于复杂手势，使用轻量级分类器
    
    关键点索引：
         8   12  16  20
         |   |   |   |
         7   11  15  19
     4   |   |   |   |
     |   6   10  14  18
     3   |   |   |   |
     |   5---9---13--17
     2    \         /
      \    \       /
       1    \     /
        \    \   /
         ------0-  (WRIST)
    """
    
    # 关键点索引常量
    WRIST = 0
    
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    
    INDEX_FINGER_MCP = 5
    INDEX_FINGER_PIP = 6
    INDEX_FINGER_DIP = 7
    INDEX_FINGER_TIP = 8
    
    MIDDLE_FINGER_MCP = 9
    MIDDLE_FINGER_PIP = 10
    MIDDLE_FINGER_DIP = 11
    MIDDLE_FINGER_TIP = 12
    
    RING_FINGER_MCP = 13
    RING_FINGER_PIP = 14
    RING_FINGER_DIP = 15
    RING_FINGER_TIP = 16
    
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20
    
    def __init__(self, min_confidence: float = 0.7):
        """
        初始化手势识别器
        
        Args:
            min_confidence: 最小置信度阈值
        """
        self.min_confidence = min_confidence
        
    def recognize(
        self, 
        landmarks: torch.Tensor,
        handedness: float,
        hand_presence: float
    ) -> Optional[GestureRecognitionResult]:
        """
        识别手势
        
        Args:
            landmarks: 手部关键点，形状 (21, 3) 或 (21, 2)
            handedness: 左右手标志 (>0.5 为右手)
            hand_presence: 手部存在置信度
            
        Returns:
            GestureRecognitionResult 或 None
        """
        if hand_presence < 0.5:
            return None
            
        # 转换为 numpy 以便计算
        if isinstance(landmarks, torch.Tensor):
            landmarks = landmarks.cpu().numpy()
        
        if isinstance(handedness, torch.Tensor):
            handedness = handedness.item()
            
        # 归一化关键点（以手腕为中心）
        normalized_landmarks = self._normalize_landmarks(landmarks)
        
        # 提取手指状态
        finger_states = self._get_finger_states(normalized_landmarks)
        
        # 按优先级识别手势
        gesture, confidence = self._classify_gesture(normalized_landmarks, finger_states)
        
        if confidence < self.min_confidence:
            gesture = GestureCategory.NONE
            
        hand_label = "Right" if handedness > 0.5 else "Left"
        
        return GestureRecognitionResult(
            gesture=gesture,
            confidence=confidence,
            handedness=hand_label,
            landmarks=landmarks
        )
    
    def _normalize_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """归一化关键点坐标"""
        # 以手腕为中心
        wrist = landmarks[self.WRIST, :2]
        normalized = landmarks.copy()
        normalized[:, :2] -= wrist
        
        # 缩放到单位长度（使用手掌大小归一化）
        palm_size = np.linalg.norm(
            landmarks[self.MIDDLE_FINGER_MCP, :2] - landmarks[self.WRIST, :2]
        )
        if palm_size > 0:
            normalized[:, :2] /= palm_size
            
        return normalized
    
    def _get_finger_states(self, landmarks: np.ndarray) -> dict:
        """
        获取每个手指的状态
        
        Returns:
            字典包含每个手指是否伸直的状态
        """
        states = {
            'thumb': self._is_thumb_extended(landmarks),
            'index': self._is_finger_extended(landmarks, 'index'),
            'middle': self._is_finger_extended(landmarks, 'middle'),
            'ring': self._is_finger_extended(landmarks, 'ring'),
            'pinky': self._is_finger_extended(landmarks, 'pinky')
        }
        return states
    
    def _is_finger_extended(self, landmarks: np.ndarray, finger: str) -> bool:
        """判断手指是否伸直（除大拇指外）"""
        finger_map = {
            'index': (self.INDEX_FINGER_TIP, self.INDEX_FINGER_PIP, self.INDEX_FINGER_MCP),
            'middle': (self.MIDDLE_FINGER_TIP, self.MIDDLE_FINGER_PIP, self.MIDDLE_FINGER_MCP),
            'ring': (self.RING_FINGER_TIP, self.RING_FINGER_PIP, self.RING_FINGER_MCP),
            'pinky': (self.PINKY_TIP, self.PINKY_PIP, self.PINKY_MCP)
        }
        
        tip_idx, pip_idx, mcp_idx = finger_map[finger]
        
        tip = landmarks[tip_idx, :2]
        pip = landmarks[pip_idx, :2]
        mcp = landmarks[mcp_idx, :2]
        wrist = landmarks[self.WRIST, :2]
        
        # 方法：指尖到手腕的距离 vs PIP关节到手腕的距离
        tip_dist = np.linalg.norm(tip - wrist)
        pip_dist = np.linalg.norm(pip - wrist)
        
        # 同时检查指尖是否在MCP上方（y坐标）
        tip_above_mcp = np.linalg.norm(tip - mcp) > np.linalg.norm(pip - mcp) * 0.8
        
        return tip_dist > pip_dist * 1.1 and tip_above_mcp
    
    def _is_thumb_extended(self, landmarks: np.ndarray) -> bool:
        """判断大拇指是否伸直（使用特殊逻辑）"""
        thumb_tip = landmarks[self.THUMB_TIP, :2]
        thumb_ip = landmarks[self.THUMB_IP, :2]
        thumb_mcp = landmarks[self.THUMB_MCP, :2]
        index_mcp = landmarks[self.INDEX_FINGER_MCP, :2]
        
        # 大拇指指尖到食指根部的距离
        tip_to_index = np.linalg.norm(thumb_tip - index_mcp)
        # 大拇指MCP到食指根部的距离
        mcp_to_index = np.linalg.norm(thumb_mcp - index_mcp)
        
        return tip_to_index > mcp_to_index * 0.8
    
    def _classify_gesture(
        self, 
        landmarks: np.ndarray, 
        finger_states: dict
    ) -> Tuple[GestureCategory, float]:
        """
        分类手势
        
        Returns:
            (手势类别, 置信度)
        """
        # 统计伸直的手指数量
        extended_count = sum(finger_states.values())
        
        # 1. 拳头 - 所有手指收起
        if extended_count == 0:
            return GestureCategory.CLOSED_FIST, 0.95
        
        # 2. 张开手掌 - 所有手指伸直
        if extended_count == 5:
            return GestureCategory.OPEN_PALM, 0.95
        
        # 3. 点赞 - 只有大拇指伸直，且向上
        if finger_states['thumb'] and extended_count == 1:
            # 检查大拇指是否向上（y坐标更小）
            thumb_tip = landmarks[self.THUMB_TIP, :2]
            thumb_mcp = landmarks[self.THUMB_MCP, :2]
            if thumb_tip[1] < thumb_mcp[1]:  # y轴向下为正
                return GestureCategory.THUMB_UP, 0.90
            else:
                return GestureCategory.THUMB_DOWN, 0.90
        
        # 4. 指向 / Pointing Up - 只有食指伸直
        if finger_states['index'] and not finger_states['middle'] and \
           not finger_states['ring'] and not finger_states['pinky']:
            index_tip = landmarks[self.INDEX_FINGER_TIP, :2]
            index_mcp = landmarks[self.INDEX_FINGER_MCP, :2]
            # 检查是否向上指
            if index_tip[1] < index_mcp[1]:
                return GestureCategory.POINTING_UP, 0.88
        
        # 5. Victory / Peace - 食指和中指伸直
        if finger_states['index'] and finger_states['middle'] and \
           not finger_states['ring'] and not finger_states['pinky']:
            # 计算食指和中指的角度来区分 Victory 和 Peace
            index_tip = landmarks[self.INDEX_FINGER_TIP, :2]
            middle_tip = landmarks[self.MIDDLE_FINGER_TIP, :2]
            finger_distance = np.linalg.norm(index_tip - middle_tip)
            
            if finger_distance > 0.3:  # 手指分开
                return GestureCategory.VICTORY, 0.90
            else:
                return GestureCategory.PEACE, 0.85
        
        # 6. OK手势 - 拇指和食指形成圆圈
        thumb_tip = landmarks[self.THUMB_TIP, :2]
        index_tip = landmarks[self.INDEX_FINGER_TIP, :2]
        thumb_index_dist = np.linalg.norm(thumb_tip - index_tip)
        
        if thumb_index_dist < 0.15 and finger_states['middle'] and \
           finger_states['ring'] and finger_states['pinky']:
            return GestureCategory.OK, 0.85
        
        # 7. Rock手势 - 食指、小指伸直，中指、无名指弯曲
        if finger_states['index'] and finger_states['pinky'] and \
           not finger_states['middle'] and not finger_states['ring']:
            return GestureCategory.ROCK, 0.88
        
        # 8. I Love You手势 - 拇指、食指、小指伸直
        if finger_states['thumb'] and finger_states['index'] and \
           finger_states['pinky'] and not finger_states['middle'] and \
           not finger_states['ring']:
            return GestureCategory.I_LOVE_YOU, 0.87
        
        # 未识别的手势
        return GestureCategory.NONE, 0.5
    
    def recognize_batch(
        self,
        landmarks_batch: torch.Tensor,
        handedness_batch: torch.Tensor,
        hand_presence_batch: torch.Tensor
    ) -> List[Optional[GestureRecognitionResult]]:
        """
        批量识别手势
        
        Args:
            landmarks_batch: 形状 (batch, 21, 3)
            handedness_batch: 形状 (batch,)
            hand_presence_batch: 形状 (batch,)
            
        Returns:
            识别结果列表
        """
        results = []
        for i in range(len(landmarks_batch)):
            result = self.recognize(
                landmarks_batch[i],
                handedness_batch[i].item(),
                hand_presence_batch[i].item()
            )
            results.append(result)
        return results


# 便捷函数
def create_gesture_recognizer(min_confidence: float = 0.7) -> HandGestureRecognizer:
    """创建手势识别器实例"""
    return HandGestureRecognizer(min_confidence=min_confidence)


if __name__ == "__main__":
    # 测试代码
    print("手势识别器测试")
    recognizer = create_gesture_recognizer()
    
    # 模拟一个张开手掌的关键点
    landmarks = torch.randn(21, 3)
    handedness = torch.tensor(0.8)  # 右手
    hand_presence = torch.tensor(0.95)
    
    result = recognizer.recognize(landmarks, handedness, hand_presence)
    if result:
        print(f"识别到手势: {result.gesture.value}")
        print(f"置信度: {result.confidence:.2f}")
        print(f"左右手: {result.handedness}")
    
    print("\n支持的手势类别:")
    for gesture in GestureCategory:
        print(f"  - {gesture.value}")

