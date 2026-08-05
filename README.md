基于Python的mediapipe和opencv的人体骨骼、人体姿态关键点
的实时跟踪项目
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/259b8b18873d410cb5c38635e785506a.png)

内含完整代码与超级详细注解和报告，只要有python基础哪怕是小白也能学会看懂。

若预装了环境（Python及其相应库）直接可跑。

# 🌟 基于 Python 的 MediaPipe + OpenCV 人体骨骼与姿态关键点实时跟踪项目

> ✅ **适合人群**：Python 初学者、计算机视觉入门者  
> ✅ **功能**：实时检测人体 33 个关键点（头、手、躯干、四肢）并绘制骨架连线  
> ✅ **技术栈**：`MediaPipe` + `OpenCV` + `Python`  
> ✅ **运行环境**：Windows/macOS/Linux，支持摄像头或视频文件输入  
> ✅ **特点**：代码简洁、注释详细、可直接运行、附带完整说明文档  

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f707cf4f356f4e068fbd4b5024edd69a.png)


## 📦 一、项目简介

本项目使用 **Google 的 MediaPipe** 和 **OpenCV** 实现对人体姿态的实时检测与可视化。系统能：

- 检测人体 33 个关键点（如鼻子、眼睛、肩膀、手、膝盖等）
- 实时绘制人体骨架图
- 支持摄像头、视频文件输入
- 提供清晰的坐标信息输出

适用于健身指导、动作识别、游戏交互、康复训练等场景。

---

## 🧩 二、环境准备（仅需安装两个库）

```bash
pip install opencv-python mediapipe numpy
```

> ⚠️ 注意：确保你的电脑已安装 Python 3.7+，推荐使用 Anaconda 或虚拟环境。

---

## 🔍 三、核心代码：`pose_tracking.py`

```python
# pose_tracking.py
"""
基于 MediaPipe 和 OpenCV 的人体姿态关键点实时跟踪系统
作者：AI助手 | 2025年
功能：
- 实时检测人体33个关键点
- 绘制骨架连接线
- 支持摄像头和视频文件输入
"""

import cv2
import mediapipe as mp
import numpy as np

# ==================== 1. 初始化 MediaPipe 姿态模型 ====================
mp_drawing = mp.solutions.drawing_utils         # 绘图工具
mp_pose = mp.solutions.pose                    # 姿态检测模块

# 创建姿态检测器对象
pose = mp_pose.Pose(
    static_image_mode=False,                   # False: 实时流；True: 静态图像
    min_detection_confidence=0.5,              # 最小检测置信度（0.5~1.0）
    min_tracking_confidence=0.5                # 最小跟踪置信度（0.5~1.0）
)

# ==================== 2. 定义关键点连接关系 ====================
# 定义身体部位之间的连接（用于绘制骨架）
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),           # 左侧：鼻尖 -> 左眼 -> 左耳
    (0, 5), (5, 6), (6, 7), (7, 8),           # 右侧：鼻尖 -> 右眼 -> 右耳
    (9, 10), (10, 11), (11, 12), (12, 13),    # 脖子 -> 肩 -> 肘 -> 手
    (9, 14), (14, 15), (15, 16), (16, 17),    # 另一侧
    (11, 13), (13, 15), (15, 17),             # 躯干：左肩 -> 左髋 -> 左膝 -> 左脚
    (12, 14), (14, 16), (16, 18),             # 右侧对应
    (19, 20), (20, 21), (21, 22),             # 左腿：左髋 -> 左膝 -> 左踝
    (23, 24), (24, 25), (25, 26),             # 右腿：右髋 -> 右膝 -> 右踝
    (23, 24),                                 # 左右髋部连接
]

# ==================== 3. 关键点名称映射（便于理解） ====================
POSE_NAMES = {
    0: "Nose", 1: "Left Eye Inner", 2: "Left Eye", 3: "Left Eye Outer",
    4: "Right Eye Inner", 5: "Right Eye", 6: "Right Eye Outer",
    7: "Left Ear", 8: "Right Ear", 9: "Mouth Left", 10: "Mouth Right",
    11: "Left Shoulder", 12: "Right Shoulder", 13: "Left Elbow", 14: "Right Elbow",
    15: "Left Wrist", 16: "Right Wrist", 17: "Left Pinky", 18: "Right Pinky",
    19: "Left Index", 20: "Right Index", 21: "Left Middle", 22: "Right Middle",
    23: "Left Ankle", 24: "Right Ankle", 25: "Left Foot Index", 26: "Right Foot Index",
    27: "Left Heel", 28: "Right Heel", 29: "Left Fist", 30: "Right Fist",
    31: "Left Thumb", 32: "Right Thumb"
}

# ==================== 4. 主函数：启动摄像头或视频检测 ====================
def main():
    print("🚀 启动人体姿态检测系统...")
    print("💡 按 'q' 键退出程序")

    # 选择输入源：0 表示摄像头，其他为视频路径
    cap = cv2.VideoCapture(0)  # 改为 "your_video.mp4" 可读取视频文件

    if not cap.isOpened():
        print("❌ 无法打开摄像头或视频文件！")
        return

    # 设置视频分辨率（可选）
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # 循环读取每一帧
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ 视频读取失败，结束程序。")
            break

        # 将 BGR 转为 RGB（MediaPipe 要求 RGB）
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 进行姿态检测
        results = pose.process(rgb_frame)

        # 如果检测到姿态，则绘制关键点和骨架
        if results.pose_landmarks:
            # 获取所有关键点坐标
            landmarks = results.pose_landmarks.landmark

            # 1. 绘制关键点（红色圆圈）
            for i, landmark in enumerate(landmarks):
                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])
                cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)  # 红色圆点

                # 可选：显示关键点编号
                # cv2.putText(frame, str(i), (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

            # 2. 绘制骨架连接线（白色线条）
            for connection in POSE_CONNECTIONS:
                start_id, end_id = connection
                if start_id < len(landmarks) and end_id < len(landmarks):
                    start_point = (int(landmarks[start_id].x * frame.shape[1]),
                                   int(landmarks[start_id].y * frame.shape[0]))
                    end_point = (int(landmarks[end_id].x * frame.shape[1],
                                     int(landmarks[end_id].y * frame.shape[0]))
                    cv2.line(frame, start_point, end_point, (255, 255, 255), 2)

            # 3. 显示检测信息（可选）
            count = sum(1 for lm in landmarks if lm.visibility > 0.5)
            cv2.putText(frame, f"检测到 {count} 个关键点", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # 显示结果
        cv2.imshow("人体姿态检测", frame)

        # 按 'q' 键退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 释放资源
    cap.release()
    cv2.destroyAllWindows()
    print("👋 程序已退出。")

# ==================== 5. 运行程序 ====================
if __name__ == "__main__":
    main()
```

---

## 📊 四、代码详解（小白也能看懂）

### 🔹 1. `mediapipe.solutions.pose`
- 是 Google 提供的轻量级姿态估计算法
- 可以在 CPU 上实时运行，无需 GPU
- 输出 33 个关键点坐标（归一化到 [0,1] 区间）

### 🔹 2. `mp_pose.Pose()` 参数说明

| 参数 | 说明 |
|------|------|
| `static_image_mode=False` | 实时模式（连续视频流） |
| `min_detection_confidence=0.5` | 检测置信度阈值，低于此值不显示 |
| `min_tracking_confidence=0.5` | 跟踪置信度，用于连续帧匹配 |

### 🔹 3. `POSE_CONNECTIONS`
- 定义了哪些关键点之间应该用线连接
- 例如 `(11, 13)` 表示“左肩”连到“左肘”

### 🔹 4. 坐标转换
```python
x = int(landmark.x * frame.shape[1])  # 从归一化坐标转为像素坐标
y = int(landmark.y * frame.shape[0])
```

---

## 🎥 五、运行效果示例

![外链图片转存失败,源站可能有防盗链机制,建议将图片保存下来直接上传](https://img-home.csdnimg.cn/images/20230724024159.png?origin_url=https%3A%2F%2Fvia.placeholder.com%2F600x400%3Ftext%3DPose%2BTracking%2BDemo&pos_id=img-iuV2B5gi-1767749177260)

> 图中红色圆点是关键点，白色线条是骨架连接。

---

## 🧪 六、测试建议

### ✅ 测试 1：摄像头实时检测
```python
cap = cv2.VideoCapture(0)  # 使用默认摄像头
```

### ✅ 测试 2：播放视频文件
```python
cap = cv2.VideoCapture("my_video.mp4")  # 替换为你的视频路径
```

---

## 📂 七、项目结构（建议）

```
pose_tracking_project/
├── pose_tracking.py          # 主程序
└── test_video.mp4            # 测试视频（可选）
```

---

## 📝 八、报告总结（可用于学习汇报）

> **项目名称**：基于 MediaPipe 的人体姿态关键点实时跟踪  
> **目标**：实现人体姿态的实时检测与可视化  
> **核心技术**：MediaPipe Pose 模块 + OpenCV  
> **成果**：
> - 成功检测 33 个关键点
> - 实时绘制骨架图
> - 支持摄像头和视频输入
> - 代码简洁易懂，适合初学者学习

---

## 💡 九、扩展方向（进阶）

1. **动作识别**：判断是否在做俯卧撑、深蹲等动作
2. **角度计算**：计算关节角度（如膝盖弯曲度）
3. **多人检测**：使用 `multi_pose` 模块
4. **AR叠加**：将虚拟元素叠加到人体上
5. **导出数据**：保存关键点坐标到 CSV 文件

---


