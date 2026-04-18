import cv2
import mediapipe as mp
import csv
import time
import os
import numpy as np
import warnings

warnings.filterwarnings('ignore')

print("==================================================")
print("🎥 数智脉搏：数据靶向清洗与裂变终端 (V8.2)")
print("==================================================")

csv_file = 'digital_pulse_v8_1.csv'

# ==========================================
# 🚦 国标八大手势严格映射
# ==========================================
gesture_map = {
    '1': '1_STOP',
    '2': '2_STRAIGHT',
    '3': '3_LEFT_TURN',
    '4': '4_LEFT_WAIT',
    '5': '5_RIGHT_TURN',
    '6': '6_LANE_CHANGE',
    '7': '7_SLOW_DOWN',
    '8': '8_PULL_OVER',
    '9': '9_UNKNOWN'
}

# ==========================================
# 🧹 数据集管理终端 (靶向清洗逻辑)
# ==========================================
if not os.path.exists(csv_file):
    open(csv_file, 'w').close()
    print("📁 未检测到历史数据，已创建全新数据集。")
else:
    print("\n[数据集管理面板]")
    print("1. 【追加模式】: 保留所有历史数据，直接启动摄像头进行补充录制。")
    print("2. 【洗牌模式】: 彻底删除某个手势的旧数据，重新录制 (强烈推荐用于纠正误报！)")

    mode = input("\n👉 请选择模式 (1 或 2): ").strip()

    if mode == '2':
        print("\n当前支持的手势列表：")
        for k, v in gesture_map.items():
            print(f"[{k}] {v}")
        target_key = input("\n👉 请输入要清除的手势编号 (1-9): ").strip()

        if target_key in gesture_map:
            target_label = gesture_map[target_key]
            print(f"\n⚠️ 正在从数据库中绞杀 [{target_label}] 的所有历史记录...")

            # 读取所有不是这个标签的数据
            cleaned_lines = []
            removed_count = 0
            with open(csv_file, 'r') as f:
                reader = csv.reader(f)
                for row in reader:
                    if row and row[0] != target_label:
                        cleaned_lines.append(row)
                    elif row:
                        removed_count += 1

            # 覆写回 CSV
            with open(csv_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerows(cleaned_lines)

            print(f"✅ 清洗完成！共斩杀 {removed_count} 条污染数据。现在你可以重新录制纯净版本了。")
        else:
            print("❌ 输入错误，直接进入追加模式。")

# ==========================================
# 🎥 启动视觉采集引擎
# ==========================================
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.7)

cap = cv2.VideoCapture(0)
STATE = 'IDLE'
current_label = ''
countdown_start_time = 0
record_start_time = 0
frame_buffer = []
RECORD_DURATION = 15.0  # 依然保持 15 秒裂变录制

print("\n🚨 摄像头已启动！按 1-9 键选择你要录制的手势。")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    current_coords = None

    if results.pose_landmarks:
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        nose = results.pose_landmarks.landmark[0]
        ls, lh = results.pose_landmarks.landmark[11], results.pose_landmarks.landmark[23]
        torso = max(np.sqrt((ls.x - lh.x) ** 2 + (ls.y - lh.y) ** 2), 0.05)
        current_coords = []
        for lm in results.pose_landmarks.landmark:
            current_coords.extend([(lm.x - nose.x) / torso, (lm.y - nose.y) / torso, (lm.z - nose.z) / torso])

    if STATE == 'IDLE':
        cv2.putText(frame, "Waiting: Press 1-9", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        key = cv2.waitKey(1) & 0xFF
        if chr(key) in gesture_map:
            current_label = gesture_map[chr(key)]
            STATE = 'COUNTDOWN';
            countdown_start_time = time.time()

    elif STATE == 'COUNTDOWN':
        remain = 3.0 - (time.time() - countdown_start_time)
        if remain > 0:
            cv2.putText(frame, f"READY: {int(remain) + 1}", (200, 240), cv2.FONT_HERSHEY_DUPLEX, 2, (0, 165, 255), 4)
        else:
            STATE = 'RECORDING';
            record_start_time = time.time();
            frame_buffer = []

    elif STATE == 'RECORDING':
        elapsed = time.time() - record_start_time
        remain = RECORD_DURATION - elapsed
        if remain > 0:
            bar_w = int((elapsed / RECORD_DURATION) * 400)
            cv2.rectangle(frame, (120, 420), (520, 440), (200, 200, 200), 2)
            cv2.rectangle(frame, (120, 420), (120 + bar_w, 440), (0, 0, 255), -1)
            cv2.putText(frame, f"RECORDING {current_label}: {remain:.1f}s", (120, 400), 1, 1.5, (0, 0, 255), 2)
            if current_coords: frame_buffer.append(current_coords)
        else:
            STATE = 'IDLE'
            if len(frame_buffer) >= 15:
                samples = 0
                with open(csv_file, 'a', newline='') as f:
                    writer = csv.writer(f)
                    for i in range(len(frame_buffer) - 15 + 1):
                        win = np.array(frame_buffer[i: i + 15])
                        tensor = np.concatenate((win.flatten(), (win[1:] - win[:-1]).flatten()))
                        writer.writerow([current_label] + tensor.tolist())
                        samples += 1
                print(f"✅ {current_label} 靶向录制完成！成功注入 {samples} 组高质量数据！\n")

    cv2.imshow('Smart Rail - Targeted Collector V8.2', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()