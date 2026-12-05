import cv2
import numpy as np
import math
import time
from rknnlite.api import RKNNLite

detector = cv2.QRCodeDetector()
detector2 = cv2.wechat_qrcode_WeChatQRCode(
    "/home/lckfb/py_work/models/detect.prototxt",
    "/home/lckfb/py_work/models/detect.caffemodel",
    "/home/lckfb/py_work/models/sr.prototxt",
    "/home/lckfb/py_work/models/sr.caffemodel")


#打开720p：w=1280，h=720
def open_camera(dev='/dev/video10', w=640, h=480):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))  
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)                            
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)                           
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                            
    return cap


#需要传入720p图像，返回扫描结果,没扫到return None
def wc_scanner(frame) :

    frame = frame[180:540,320:960]
    frame = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    frame = cv2.GaussianBlur(frame, (3, 3), 0)

    clahe= cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    frame = clahe.apply(frame)

    blur = cv2.GaussianBlur(frame, (0, 0), 2.0)
    frame = cv2.addWeighted(frame, 1.5, blur, -0.5, 0)

    data, points = detector2.detectAndDecode(frame)

    if data :
        return data
    else :
        return None

#找轮廓的，后面函数用得到
def find_contour (frame,high:list,low:list) :
    lb = np.array(low)
    ub = np.array(high)
    hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv,lb,ub)

    kernel = np.ones((5, 5), np.uint8)
    mask_clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours :
        return None

    target = max(contours, key=cv2.contourArea)

    return target


#high和low数据顺序是[h,s,v],return物品中心在画面的水平位置，这个是看球的
def hsv_color_circle (frame,high:list,low:list) :
    target = find_contour(frame,high,low)

    # 面积筛，之后测试在完善
    # s = cv2.contourArea(target)
    # if s < xx :
    #     return None

    if target is not None:
        (cx, cy), radius = cv2.minEnclosingCircle(target)
        cx, cy = int(cx), int(cy)
        return cx,cy
    else :
        return None


#同上，这个是看圆台的，不过这个是矩形识别，x准y不准
def hsv_color_square (frame,high:list,low:list) :
    target = find_contour(frame,high,low)

    # 面积筛，之后测试在完善
    # s = cv2.contourArea(target)
    # if s < xx :
    #     return None

    if target is not None :
        x, y, w, h = cv2.boundingRect(target)
        cx = (x + w )/ 2
        cy = (y + h )/ 2
        return cx ,cy
    else :
        return None


#寻找在水平方向上离中心最近的原，传入帧，传出圆心，没有return None
def find_nearest_circle(frame) :
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    kernel = np.ones((3, 3), np.uint8)
    gray = cv2.morphologyEx(gray,cv2.MORPH_OPEN,kernel)
    gray = cv2.morphologyEx(gray,cv2.MORPH_CLOSE,kernel)

    #二值化阈值可能要调，参考（110，150）
    ret,binary = cv2.threshold(gray,130,255,type=cv2.THRESH_BINARY)

    contours , hierarchy = cv2.findContours(binary,cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE)

    center_list = list()

    for contour in contours :

        # 面积筛，之后测试需要完善
        s = cv2.contourArea(contour)
        if s < 5000 or s > 60000 :
            continue

        epsilon = 0.04 * cv2.arcLength(contour,True)
        approx = cv2.approxPolyDP(contour,epsilon,True)
        
        corners = len(approx)
        if corners > 5 :
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            (cx, cy) = (int(cx), int(cy))
            center_list.append((cx, cy))


    count = len(center_list)
    if count > 1 :
        dist_dict = dict()
        for i in center_list :
            dx = i[0] - 320
            if dx >= 0 :
                dist_dict[i] = dx
            else :
                dist_dict[i] = -dx

        min_key = min(dist_dict, key=dist_dict.get)

        return min_key

    elif count == 1 :
        return center_list[0]
    else :
        return None







#寻路部分，目前只能识别黑色斜坡，灰色路面和白色边框分不了，最后用road_angle()

#提取道路mask，问题出在这
def road_mask (frame) : 
    hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)

    lb0 = np.array([40,0,0])
    ub0 = np.array([95,255,80])

    lb1 = np.array([52,0,140])
    ub1 = np.array([70,32,185])

    mask0 = cv2.inRange(hsv,lb0,ub0)
    mask1 = cv2.inRange(hsv,lb1,ub1)

    mask = cv2.bitwise_or(mask0, mask1)

    kernel = np.ones((10, 10), np.uint8)

    mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)

    return mask

#将在mask可以识别为道路的白线取中心
def row_center(row):
    best_x, best_w = None, 0
    start = -1    
    for x, v in enumerate(row):
        if v:
            if start < 0:
                start = x
            w = x - start + 1
            if w > best_w:
                best_w = w
                best_x = start + (w - 1) / 2.0
        else:
            start = -1
    return best_x, best_w



#找mask中可以识别为道路的白线（最长的）
def road_points(mask):
    h = mask.shape[0]
    y_start = int(h * 0.5)
    y_end = int(h * 0.9)

    points = []
    for y in range(y_start, y_end, 20):
        x, width = row_center(mask[y])
        if x is None or width < 50:
            continue
        points.append((x, y))
    return points


#计算角度，也是最后用到的函数
def road_angle(frame):
    mask = road_mask(frame)
    points = road_points(mask)

    if len(points) < 2: 
        return 0.0, False, mask, points

    pts = np.array(points, np.float32)
    vx, vy, _, _ = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()

    if vy > 0:
        vx, vy = -vx, -vy

    angle = math.degrees(math.atan2(vx, -vy))
    
    return angle, True, mask, points




#yolo部分，目前在安置区的模型应该可以用了，目前要微调
#排爆区模型rknn/t1_v4.rknn（未上版测试，不如v6），
#         rknn/t1_v6.rknn（未测试，场地被占用了）
#安置区模型rknn/t2_v4.rknn（上版测试，可以光线变暗会让红色圆台识别出问题，和电脑直接跑的效果差别不大），
#         rknn/t2_v5.rknn（这个是v4版本的补丁，未上版测试，pt版本抗光线变暗较强）
#最终模型new_v3,已上版测试，目前没发现问题


#ai写的，可以运行，主要是yolo会识别多个目标去重用的，这个是单类去重
def nms(boxes, scores, iou_thr=0.45):
    """单类 NMS。boxes: (N,4) xyxy, scores: (N,)；返回保留索引"""
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        a1 = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        a2 = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1])
        iou = inter / (a1 + a2 - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


#ai写的，可以运行，主要是yolo会识别多个目标去重用的，这个是多类去重
def nms_per_class(boxes, scores, classes, iou_thr=0.45):
    """多类：每类各做一次 NMS，再合并索引"""
    keep_all = []
    for c in np.unique(classes):
        idx = np.where(classes == c)[0]
        keep_all.extend(idx[nms(boxes[idx], scores[idx], iou_thr)].tolist())
    return sorted(keep_all)


#ai写的为主，可以运行，传入frame和已经初始化的模型rk，返回一个列表,每个元素含物块id和一组对角坐标
#列表结构[[id，x1,y1,x2,y2],[id，x1,y1,x2,y2],...]
#id到物块的映射如下

#名字是：颜色_形状
# s是球，t是那个类圆台，b是桶
# 特别的rblue是淡蓝色，

#排爆区模型
# NAMES_T1 = {
#     0: "black_b",
#     1: "red_s",
#     2: "blue_s",
#     3: "green_s",}

#安置区模型
# NAMES_T2 = {
#     0: "red_t",
#     1: "black_t",
#     2: "blue_t",
#     3: "red_s",
#     4: "blue_s",
#     5: "black_s",
#     6: "yellow_t",
#     7: "rblue_t",
#     8: "green_t", }

def yolo_find(frame, rk):
    IMGSZ, CONF =  640, 0.5
    h, w = frame.shape[:2]
    scale = min(IMGSZ / h, IMGSZ / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    dx, dy = (IMGSZ - nw) // 2, (IMGSZ - nh) // 2

    canvas = np.full((IMGSZ, IMGSZ, 3), 114, np.uint8)
    canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(frame, (nw, nh))
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    inp = np.expand_dims(rgb, 0)

    boxes, scores = rk.inference(inputs=[inp], data_format="nhwc")[:2]

    b, s = boxes[0].T, scores[0].T
    cls, conf = s.argmax(1), s.max(1)
    keep = conf > CONF
    xywh, confidence, classes = b[keep], conf[keep], cls[keep]

    if len(xywh) == 0:               
        return []

    xyxy = np.stack([
        xywh[:, 0] - xywh[:, 2] / 2,
        xywh[:, 1] - xywh[:, 3] / 2,
        xywh[:, 0] + xywh[:, 2] / 2,
        xywh[:, 1] + xywh[:, 3] / 2,
    ], axis=1)

    idx = nms_per_class(xyxy, confidence, classes, iou_thr=0.45)
    xyxy, confidence, classes = xyxy[idx], confidence[idx], classes[idx]

    x1 = (xyxy[:, 0] - dx) / scale    
    y1 = (xyxy[:, 1] - dy) / scale
    x2 = (xyxy[:, 2] - dx) / scale
    y2 = (xyxy[:, 3] - dy) / scale

    end = []
    for i in range(len(x1)):
        end.append([int(classes[i]), int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i])])
    return end

def read(ser) :
    line = ser.readline()     
    if not line:
        return None                   
    text = line.decode("ascii", "replace").strip()
    if not text:
        return None
    return text

def send(ser, ch):
    ser.write(ch.encode("utf_8"))

NET_NAMES = {
    0:  "red_t",
    1:  "black_t",
    2:  "blue_t",
    3:  "yellow_t",
    4:  "rblue_t",
    5:  "green_t",
    6:  "red_s",
    7:  "blue_s",
    8:  "green_s",
    9:  "black_s",
    10: "black_b",}

Rx = 320 #抓取窗中心
Tx = 25 #抓取窗的半宽
color_fram = 3 #目标颜色需要连续被识别到的帧数
timeout = 30.0 #单次救援区识别超时
max_fram = 4 #静止时cx变化最大px
stable_fram = 4 #连续满足条件都帧数
lost_fram = 5 #连续丢失的帧数

#选取目标颜色圆台
def pick_target(dets, name):
    target = None
    for cls_id, x1, y1, x2, y2 in dets or []:
        if NET_NAMES.get(cls_id) != name:
            continue
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        if target is None or abs(cx - Rx) < abs(target[0] - Rx):
            target = (cx, cy)
    return target

from collections import deque

class GraspJudge:

    def __init__(self):
        self.hist = deque(maxlen=stable_fram)
        self.lost = 0

    def update(self, target):
        if target is None:
            self.lost += 1
            self.hist.clear()          # 丢一帧即清空，保证连续帧都在窗内
            return "lost"
        self.lost = 0
        cx = target[0]
        if abs(cx - Rx) > Tx:          # 还没转到中间(或已转过)
            self.hist.clear()
            return "off_center"
        self.hist.append(cx)
        if len(self.hist) < stable_fram:
            return "stabilizing"
        h = list(self.hist)
        if all(abs(h[i] - h[i - 1]) <= max_fram for i in range(1, len(h))):
            return "ready"
        return "moving" 

#等待串口发送信号“S”
def wait_cmd(ser, text, timeout=None):
    t0 = time.time()
    while timeout is None or time.time() - t0 < timeout:
        line = ser.readline()
        if not line:
            continue
        text1 = line.decode("ascii", "replace").strip()
        if text1 == text:
            return True
    return False
