import cv2
import numpy as np
from rknnlite.api import RKNNLite
import preview

p = preview.Preview().start()


MODEL, IMGSZ, CONF = "models/t2_v4.rknn", 640, 0.5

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


def nms_per_class(boxes, scores, classes, iou_thr=0.45):
    """多类：每类各做一次 NMS，再合并索引"""
    keep_all = []
    for c in np.unique(classes):
        idx = np.where(classes == c)[0]
        keep_all.extend(idx[nms(boxes[idx], scores[idx], iou_thr)].tolist())
    return sorted(keep_all)




# def find(frame,rk) :
#     h, w = frame.shape[:2]
#     scale = min(IMGSZ / h, IMGSZ / w)
#     nh, nw = int(round(h * scale)), int(round(w * scale))
#     dx, dy = (IMGSZ - nw) // 2, (IMGSZ - nh) // 2

#     canvas = np.full((IMGSZ, IMGSZ, 3), 114, np.uint8)      
#     canvas[dy:dy+nh, dx:dx+nw] = cv2.resize(frame , (nw, nh))
#     rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)            
#     inp = np.expand_dims(rgb, 0)  

#     boxes, scores = rk.inference(inputs=[inp], data_format="nhwc")[:2]

#     b, s = boxes[0].T, scores[0].T      
#     cls, conf = s.argmax(1), s.max(1)
#     keep = conf > CONF
#     xywh, confidence, classes = b[keep], conf[keep], cls[keep]

#     if len(conf) == 0:                   
#         return []

#     xyxy = np.stack([
#         xywh[:, 0] - xywh[:, 2] / 2,
#         xywh[:, 1] - xywh[:, 3] / 2,
#         xywh[:, 0] + xywh[:, 2] / 2,
#         xywh[:, 1] + xywh[:, 3] / 2,
#     ], axis=1)


#     idx = nms_per_class(xyxy, confidence, classes, iou_thr=0.45)
#     xyxy, confidence, classes = xyxy[idx], confidence[idx], classes[idx]

#     x1 = (xywh[:, 0] - xywh[:, 2] / 2 - dx) / scale
#     y1 = (xywh[:, 1] - xywh[:, 3] / 2 - dy) / scale
#     x2 = (xywh[:, 0] + xywh[:, 2] / 2 - dx) / scale
#     y2 = (xywh[:, 1] + xywh[:, 3] / 2 - dy) / scale

#     end = list()

#     for i in range(len(x1)):
#         xi1, yi1, xi2, yi2 = int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i])
#         date = [classes[i],xi1, yi1, xi2, yi2]
#         end.append(date)

#     return end

def find(frame, rk):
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

    if len(xywh) == 0:                      # ← 修正：判断过滤后的数量
        return []

    xyxy = np.stack([
        xywh[:, 0] - xywh[:, 2] / 2,
        xywh[:, 1] - xywh[:, 3] / 2,
        xywh[:, 0] + xywh[:, 2] / 2,
        xywh[:, 1] + xywh[:, 3] / 2,
    ], axis=1)

    idx = nms_per_class(xyxy, confidence, classes, iou_thr=0.45)
    xyxy, confidence, classes = xyxy[idx], confidence[idx], classes[idx]

    x1 = (xyxy[:, 0] - dx) / scale          # ← 修正：从 NMS 后的框算
    y1 = (xyxy[:, 1] - dy) / scale
    x2 = (xyxy[:, 2] - dx) / scale
    y2 = (xyxy[:, 3] - dy) / scale

    end = []
    for i in range(len(x1)):
        end.append([int(classes[i]), int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i])])
    return end




NAMES_T1 = {
    0: "black_b",
    1: "red_s",
    2: "blue_s",
    3: "green_s",
}

NAMES_T2 = {
    0: "red_t",
    1: "black_t",
    2: "blue_t",
    3: "red_s",
    4: "blue_s",
    5: "black_s",
    6: "yellow_t",
    7: "rblue_t",
    8: "green_t",
}





rk = RKNNLite()
assert rk.load_rknn(MODEL) == 0
assert rk.init_runtime() == 0

cap = cv2.VideoCapture('/dev/video10', cv2.CAP_V4L2)

while True :
    ret,frame = cap.read()
    if not ret :
        break

    end = find(frame,rk)

    for i in end :
        cls,x1,y1,x2,y2 = NAMES_T2[int(i[0])],i[1],i[2],i[3],i[4]
        cv2.rectangle(frame,(x1, y1),(x2, y2),(0,0,255),5)
        cv2.putText(frame,f"{cls}",(x1, y1),cv2.FONT_HERSHEY_COMPLEX,1,(0,0,255),6)

    p.push(frame)


rk.release()
cap.release()
cv2.destroyAllWindows()