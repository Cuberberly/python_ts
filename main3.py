import time
import serial
from rknnlite.api import RKNNLite
from tool import open_camera, wc_scanner, yolo_find
from tool import pick_target, send, wait_cmd, GraspJudge

FRAME_W, FRAME_H = 640, 480

# 二维码第二位即救援区颜色
RESCUE_DICT = {1: "red_t", 2: "yellow_t", 3: "green_t",
               4: "rblue_t", 5: "blue_t", 6: "black_t"}


color_fram = 3     # 目标颜色需要连续被识别到的帧数

ser = serial.Serial("/dev/ttyS1", 115200, timeout=0.1)

# 初始化 YOLO + 640x480 相机
rk = RKNNLite()
assert rk.load_rknn("models/new_v3") == 0
assert rk.init_runtime() == 0
cap = open_camera(dev="/dev/video10", w=FRAME_W, h=FRAME_H)

#交互
while True :
    line = ser.readline()     
    if not line:
        continue                    
    text = line.decode("ascii", "replace")
    if not text:
        continue

    if text == 'S' :
        break

judge = GraspJudge()
confirm = 0
grabbed = False
t0 = time.time()

while time.time() - t0 < RESCUE_TIMEOUT:
    ok, frame = cap.read()
    if not ok:
        continue

    target = pick_target(yolo_find(frame, rk), name)

    # 目标颜色需连续被检出若干帧才采信(抑制偶发误检、浅蓝/深蓝串色)
    confirm = confirm + 1 if target else 0
    if target and confirm < color_fram:
        target = None

    if judge.update(target) == "ready":
        send(ser, "T")                       # 通知 MCU 抓取
        grabbed = True
        break

if not grabbed:
    send(ser, "N")                           # 超时未找到

# 抓取完成后 MCU 发 'D'；place_color = task["place_color"] 交给下一阶段
wait_cmd(ser, "D", timeout=10)

rk.release()
cap.release()
