
import argparse
import time

import cv2
import numpy as np
from rknnlite.api import RKNNLite

IMGSZ = 640
PAD = 114


def letterbox(im):
    h, w = im.shape[:2]
    r = min(IMGSZ / h, IMGSZ / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    canvas = np.full((IMGSZ, IMGSZ, 3), PAD, np.uint8)
    top, left = (IMGSZ - nh) // 2, (IMGSZ - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(im, (nw, nh))
    return canvas, r, left, top


def xywh2xyxy(x):
    y = np.empty_like(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def nms(boxes, scores, thr):
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        a1 = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        a2 = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1])
        iou = inter / (a1 + a2 - inter + 1e-9)
        order = order[1:][iou <= thr]
    return keep


def postprocess(boxes_out, scores_out, conf_thr, iou_thr, r, dx, dy):
    boxes_xywh = boxes_out[0].T          # (8400, 4)
    scores = scores_out[0].T             # (8400, nc)
    cls = scores.argmax(axis=1)
    conf = scores.max(axis=1)
    mask = conf > conf_thr
    if not mask.any():
        return []
    boxes = xywh2xyxy(boxes_xywh[mask])
    conf = conf[mask]
    cls = cls[mask]

    out = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        for k in nms(boxes[idx], conf[idx], iou_thr):
            x1, y1, x2, y2 = boxes[idx][k]
            out.append(((x1 - dx) / r, (y1 - dy) / r, (x2 - dx) / r, (y2 - dy) / r,
                        int(c), float(conf[idx][k])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", default="0")
    ap.add_argument("--conf", type=float, default=0.8)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--save", default="")
    ap.add_argument("--names", default="")
    args = ap.parse_args()
    names = args.names.split(",") if args.names else []

    rk = RKNNLite()
    if rk.load_rknn(args.model) != 0:
        raise SystemExit("加载模型失败")
    if rk.init_runtime() != 0:
        raise SystemExit("初始化 NPU 失败")

    if args.source.isdigit():
        cap = cv2.VideoCapture(int(args.source))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        queue = None
    else:
        cap = None
        img = cv2.imread(args.source)
        if img is None:
            raise SystemExit(f"读不到图片: {args.source}")
        queue = [img]

    n, t_fps = 0, time.time()
    while True:
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                break
        else:
            if not queue:
                break
            frame = queue.pop(0)

        img, r, dx, dy = letterbox(frame)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = np.expand_dims(img, 0)

        t0 = time.time()
        outs = rk.inference(inputs=[img], data_format="nhwc")
        infer_ms = (time.time() - t0) * 1000

        dets = postprocess(outs[0], outs[1], args.conf, args.iou, r, dx, dy)

        for x1, y1, x2, y2, c, cf in dets:
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            label = f"{names[c] if c < len(names) else c} {cf:.2f}"
            cv2.putText(frame, label, (int(x1), max(int(y1) - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        print(f"检出 {len(dets)} 个 | 推理 {infer_ms:.1f} ms", flush=True)
        for d in dets:
            nm = names[d[4]] if d[4] < len(names) else d[4]
            print(f"   cls={nm} conf={d[5]:.3f} box=({d[0]:.0f},{d[1]:.0f},{d[2]:.0f},{d[3]:.0f})", flush=True)

        if args.save:
            cv2.imwrite(args.save, frame)
            print("已保存:", args.save)
            break

        n += 1
        if time.time() - t_fps >= 1:
            print(f"FPS {n / (time.time() - t_fps):.1f}", flush=True)
            n, t_fps = 0, time.time()

    if cap is not None:
        cap.release()


if __name__ == "__main__":
    main()
