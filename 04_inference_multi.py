import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import joblib
import os
import warnings

warnings.filterwarnings('ignore')
print("==================================================")
print("🏙️  街头实战版启动：已开启 [黄马甲视觉靶向锁定] 模块")
print("==================================================")

model_path = 'digital_pulse_v8_1.pkl'
if not os.path.exists(model_path): raise ValueError("模型不存在，请先运行 02_train.py！")

brain_model = joblib.load(model_path)
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.7)

history_window = deque(maxlen=15)
# 参数精调
MOTION_THRESHOLD = 0.06
VISIBILITY_THRESHOLD = 0.6
EMA_ALPHA = 0.20
CONFIDENCE_THRESHOLD = 0.55
CONFIRM_FRAMES = 10
MAX_HOLD_FRAMES = 15

candidate = "Unknown"
confirm_cnt = 0
locked_act = "Unknown"
hold_cnt = 0
smoothed_probs = None

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    
    # ==========================================
    # 🟡 视觉雷达：靶向锁定黄色马甲交警
    # ==========================================
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # 设定黄色的 HSV 阈值区间 (可根据当地路况和光照微调)
    lower_yellow = np.array([15, 80, 80])
    upper_yellow = np.array([35, 255, 255])
    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 默认输入为原图 (如果没有检测到马甲，则回退到全局识别模式避免系统致盲)
    mp_input_frame = frame 
    target_locked = False
    
    if contours:
        # 找出面积最大的黄色区块
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        # 面积阈值过滤噪点
        if area > 800:  
            target_locked = True
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            # UI: 绘制靶向锁定框
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.putText(frame, f"TARGET LOCKED (Area: {int(area)})", (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

            # 构建视觉隧道 (安全臂展冗余设计)
            center_x = x + w // 2
            roi_w = int(w * 3.5) # 躯干宽度的 3.5 倍作为保留区
            
            x1 = max(0, center_x - roi_w // 2)
            x2 = min(frame.shape[1], center_x + roi_w // 2)
            
            # 隧道遮罩：画面全黑，仅保留目标的垂直通道
            mp_input_frame = np.zeros_like(frame)
            mp_input_frame[:, x1:x2] = frame[:, x1:x2]
            
            # UI: 绘制隧道边界线 (灰色辅助线)
            cv2.rectangle(frame, (x1, 0), (x2, frame.shape[0]), (50, 50, 50), 1)

    # 喂给 MediaPipe 大脑的，是经过隧道过滤的画面 mp_input_frame
    results = pose.process(cv2.cvtColor(mp_input_frame, cv2.COLOR_BGR2RGB))

    # ==========================================
    # 🧠 核心推理与调度引擎
    # ==========================================
    ui_prob = "AI Waiting..."
    ui_status = "Status: Idle"
    
    if not target_locked:
        ui_status = "Scanning for Yellow Vest..."

    if results.pose_landmarks:
        key_lms = [11, 12, 15, 16]
        vis = sum([results.pose_landmarks.landmark[i].visibility for i in key_lms]) / 4

        if vis < VISIBILITY_THRESHOLD:
            locked_act = "Unknown"
            hold_cnt = 0
            confirm_cnt = 0
            if target_locked: ui_status = "Target Locked but Low Vis"
            raw_pred = "Unknown"
            final_conf = 0.0
        else:
            # 注意：这里我们依然把骨架绘制在 frame (原图) 上，保证视觉美观
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            nose = results.pose_landmarks.landmark[0]
            ls = results.pose_landmarks.landmark[11]
            lh = results.pose_landmarks.landmark[23]
            torso = max(np.sqrt((ls.x - lh.x) ** 2 + (ls.y - lh.y) ** 2), 0.05)
            curr = []
            for lm in results.pose_landmarks.landmark:
                curr.extend([(lm.x - nose.x) / torso, (lm.y - nose.y) / torso, (lm.z - nose.z) / torso])
            history_window.append(curr)

            if len(history_window) == 15:
                arr = np.array(history_window)
                max_swing = max(np.max(arr[:, 46]) - np.min(arr[:, 46]), np.max(arr[:, 49]) - np.min(arr[:, 49]))
                input_v = np.concatenate((arr.flatten(), (arr[1:] - arr[:-1]).flatten())).reshape(1, -1)
                probs = brain_model.predict_proba(input_v)[0]
                if smoothed_probs is None:
                    smoothed_probs = probs
                else:
                    smoothed_probs = EMA_ALPHA * probs + (1 - EMA_ALPHA) * smoothed_probs

                best_idx = np.argmax(smoothed_probs)
                final_conf = smoothed_probs[best_idx]
                raw_pred = brain_model.classes_[best_idx]

                # 动静双轨过滤
                if max_swing < MOTION_THRESHOLD:
                    if 'STOP' not in raw_pred: raw_pred = 'Unknown'; final_conf = 0.0
                elif 'STOP' in raw_pred:
                    raw_pred = 'Unknown'; final_conf = 0.0
            else:
                raw_pred = 'Buffering'; final_conf = 0.0

        # --- 滞回状态机 ---
        if final_conf > CONFIDENCE_THRESHOLD and raw_pred != 'Unknown':
            if raw_pred == candidate:
                confirm_cnt += 1
            else:
                candidate = raw_pred; confirm_cnt = 1

            if confirm_cnt >= CONFIRM_FRAMES:
                locked_act = candidate
                hold_cnt = MAX_HOLD_FRAMES
                ui_status = f"Locked: {locked_act}"
            else:
                ui_status = f"Hesitating ({candidate})... {confirm_cnt}/{CONFIRM_FRAMES}"
                if locked_act != "Unknown": hold_cnt -= 1
        else:
            confirm_cnt = 0
            if locked_act != "Unknown":
                hold_cnt -= 1
                ui_status = f"Holding... {hold_cnt}f"
                if hold_cnt <= 0: locked_act = "Unknown"
            elif target_locked:
                ui_status = "Target Tracked & Waiting..."

        ui_prob = f"AI: {raw_pred} ({final_conf * 100:.1f}%)"

    # ==========================================
    # 🖥️ HUD UI 渲染
    # ==========================================
    fw = frame.shape[1]
    cv2.putText(frame, ui_status, (fw - 380, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
    cv2.putText(frame, ui_prob, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    color = (0, 0, 255) if locked_act == "Unknown" else (0, 255, 0)
    
    # 标签拆分逻辑 (支持 3_LEFT_TURN 等多段格式)
    if '_' in locked_act:
        parts = locked_act.split('_')
        if len(parts) >= 3:
            disp = '-'.join(parts[1:3])
        else:
            disp = parts[1]
    else:
        disp = locked_act

    cv2.putText(frame, f"EXECUTE: {disp}", (20, 140), cv2.FONT_HERSHEY_DUPLEX, 1.2, color, 3)

    cv2.imshow('V8.2 Dispatch Engine - Street Mode', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()