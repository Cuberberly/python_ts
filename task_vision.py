"""
【包含核心函数】
1. detect_bomb_sphere      : 排爆区 — 目标颜色球形爆炸物识别
2. detect_bomb_bucket      : 排爆区 — 黑色排爆桶口中心识别
3. track_turntable_target  : 救援转盘区 — 6 色圆台目标识别（含浅蓝/深蓝 Lab 二次校验）
4. judge_turntable_grasp   : 救援转盘区 — 质心位置 + 帧间测速判定抓取时机
5. detect_placement_circle : 物料安置区 — 红/蓝/黑目标安置圆圈识别
6. detect_ball_in_circle   : 物料安置区 — 圈内小球检测与移出后清空复检
"""

from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# 预分配形态学核，避免每帧重复创建
_KERNEL_3 = np.ones((3, 3), np.uint8)
_KERNEL_5 = np.ones((5, 5), np.uint8)

# 6 色 + 通用蓝默认 HSV 阈值（还需现场调整）
DEFAULT_HSV_CONFIG: Dict[str, Tuple[List[int], List[int]]] = {
    "red": ([165, 110, 50], [10, 255, 255]),
    "yellow": ([18, 100, 100], [36, 255, 255]),
    "green": ([40, 70, 70], [85, 255, 255]),
    "light_blue": ([85, 70, 100], [104, 255, 255]),
    "dark_blue": ([105, 100, 40], [130, 255, 255]),
    "blue": ([90, 80, 45], [130, 255, 255]),
    "black": ([0, 0, 0], [180, 95, 75]),
}

# 二维码数字 -> 颜色名映射（对应赛题 X+Y+Z 规则）
BOMB_COLOR_MAP: Dict[int, str] = {1: "blue", 2: "green", 3: "red"}
RESCUE_COLOR_MAP: Dict[int, str] = {
    1: "red",
    2: "yellow",
    3: "green",
    4: "light_blue",
    5: "dark_blue",
    6: "black",
}
PLACE_COLOR_MAP: Dict[int, str] = {1: "red", 2: "blue", 3: "black"}


# 内部通用辅助
def _crop_roi(frame: np.ndarray, roi: Optional[Tuple[int, int, int, int]]):
    """按 (x1, y1, x2, y2) 裁剪 ROI，返回 (子图, ox, oy)；roi=None 时返回原图。"""
    if roi is None:
        return frame, 0, 0
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, int(roi[0])))
    y1 = max(0, min(h - 1, int(roi[1])))
    x2 = max(x1 + 1, min(w, int(roi[2])))
    y2 = max(y1 + 1, min(h, int(roi[3])))
    return frame[y1:y2, x1:x2], x1, y1


def _build_hsv_mask(hsv: np.ndarray, low: List[int], high: List[int], kernel: np.ndarray = _KERNEL_5) -> np.ndarray:
    """生成 HSV 二值掩膜（支持 low[0]>high[0] 红色跨界自动合并）并做开闭运算去噪。"""
    if low[0] <= high[0]:
        mask = cv2.inRange(hsv, np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8))
    else:
        m1 = cv2.inRange(hsv, np.array([0, low[1], low[2]], dtype=np.uint8), np.array(high, dtype=np.uint8))
        m2 = cv2.inRange(hsv, np.array(low, dtype=np.uint8), np.array([180, high[1], high[2]], dtype=np.uint8))
        mask = cv2.bitwise_or(m1, m2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def _get_hsv_range(color: str, hsv_config: Optional[Dict[str, Tuple[List[int], List[int]]]] = None):
    """按颜色名获取 (low, high) HSV 阈值。"""
    cfg = hsv_config if hsv_config is not None else DEFAULT_HSV_CONFIG
    if color not in cfg:
        raise KeyError(f"未知颜色配置: {color}")
    return cfg[color]


def _contour_circularity(contour: np.ndarray, area: float) -> float:
    """计算轮廓圆形度 4*pi*A / P^2。"""
    peri = cv2.arcLength(contour, True)
    if peri <= 0:
        return 0.0
    return float(4.0 * math.pi * area / (peri * peri))


def disambiguate_blue_lab(bgr_img: np.ndarray, contour: np.ndarray, l_thresh: float = 140.0) -> str:
    """利用 Lab 空间 L* 亮度中值辅助区分浅蓝(PLA，偏亮)与深蓝(ABS，偏暗)。"""
    x, y, w, h = cv2.boundingRect(contour)
    patch = bgr_img[y : y + h, x : x + w]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [contour - [x, y]], -1, 255, -1)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
    l_vals = lab[:, :, 0][mask == 255]
    if l_vals.size == 0:
        return "dark_blue"
    return "light_blue" if float(np.median(l_vals)) >= l_thresh else "dark_blue"


#  1. 排爆区：目标色爆炸物（球体）识别 
def detect_bomb_sphere(
    frame: np.ndarray,
    color: str,
    roi: Optional[Tuple[int, int, int, int]] = None,
    hsv_config: Optional[Dict[str, Tuple[List[int], List[int]]]] = None,
    min_area: float = 400,
    max_area: float = 50000,
    min_circularity: float = 0.55,
) -> Optional[dict]:
    """
    识别排爆区目标颜色球形爆炸物（红/绿/蓝）。
    参数: frame BGR帧; color 颜色名; roi 可选(x1,y1,x2,y2); hsv_config 可选自定义阈值; min/max_area 面积范围; min_circularity 最小圆形度
    返回: {'cx','cy','radius','area','circularity','color'}（全图坐标），未找到返回 None
    """
    sub, ox, oy = _crop_roi(frame, roi)
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    low, high = _get_hsv_range(color, hsv_config)
    mask = _build_hsv_mask(hsv, low, high, _KERNEL_5)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        circ = _contour_circularity(cnt, area)
        if circ < min_circularity:
            continue
        if best is None or area > best["area"]:
            (cx, cy), r = cv2.minEnclosingCircle(cnt)
            best = {
                "cx": int(cx) + ox,
                "cy": int(cy) + oy,
                "radius": int(r),
                "area": float(area),
                "circularity": round(circ, 3),
                "color": color,
            }
    return best


# 2. 排爆区：黑色排爆桶口识别
def detect_bomb_bucket(
    frame: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]] = None,
    ref_x: Optional[int] = None,
    black_high: Tuple[int, int, int] = (180, 95, 75),
    min_area: float = 1500,
    max_area: float = 80000,
    min_circularity: float = 0.55,
) -> Optional[dict]:
    """
    识别排爆区黑色排爆桶口，优先返回水平方向离 ref_x 最近的目标。
    参数: frame BGR帧; roi 可选裁剪区; ref_x 对位参考X(默认画面中心); black_high 黑色HSV上限; min/max_area 面积范围; min_circularity 最小圆形度
    返回: {'cx','cy','radius','area','circularity'}（全图坐标），未找到返回 None
    """
    sub, ox, oy = _crop_roi(frame, roi)
    target_x = (frame.shape[1] // 2) if ref_x is None else int(ref_x)

    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    mask = _build_hsv_mask(hsv, [0, 0, 0], list(black_high), _KERNEL_5)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        ratio = w / float(h) if h > 0 else 0.0
        if not (0.65 <= ratio <= 1.55):  # 兼容俯视轻微椭圆变形
            continue
        circ = _contour_circularity(cnt, area)
        if circ < min_circularity:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(cnt)
        candidates.append(
            {
                "cx": int(cx) + ox,
                "cy": int(cy) + oy,
                "radius": int(r),
                "area": float(area),
                "circularity": round(circ, 3),
            }
        )

    if not candidates:
        return None
    return min(candidates, key=lambda c: abs(c["cx"] - target_x))


# 3. 救援转盘区：6 色圆台目标识别
def track_turntable_target(
    frame: np.ndarray,
    color: str,
    roi: Optional[Tuple[int, int, int, int]] = None,
    hsv_config: Optional[Dict[str, Tuple[List[int], List[int]]]] = None,
    min_area: float = 500,
    max_area: float = 60000,
    use_lab_blue: bool = True,
    blue_l_thresh: float = 140.0,
) -> Optional[dict]:
    """
    在转盘抓取扇区 ROI 内识别目标色圆台（含浅蓝/深蓝 Lab 二次校验，用轮廓矩求质心）。
    参数: frame BGR帧; color 目标颜色名; roi 抓取扇区; hsv_config 自定义阈值; use_lab_blue 启用Lab区分浅/深蓝; blue_l_thresh Lab亮度分界值
    返回: {'cx','cy','bbox':(x,y,w,h),'area','color'}（全图坐标），未找到返回 None
    """
    sub, ox, oy = _crop_roi(frame, roi)
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    low, high = _get_hsv_range(color, hsv_config)
    mask = _build_hsv_mask(hsv, low, high, _KERNEL_5)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        ratio = w / float(h) if h > 0 else 0.0
        if not (0.35 <= ratio <= 2.2):  # 过滤细长反光条或无关边缘
            continue

        # 浅蓝(PLA)与深蓝(ABS)易在光照下串色，用 Lab 亮度中值二次确认
        if use_lab_blue and color in ("light_blue", "dark_blue"):
            if disambiguate_blue_lab(sub, cnt, l_thresh=blue_l_thresh) != color:
                continue

        if best is None or area > best["area"]:
            m = cv2.moments(cnt)
            if m["m00"] > 0:
                cx = int(m["m10"] / m["m00"]) + ox
                cy = int(m["m01"] / m["m00"]) + oy
            else:
                cx = int(x + w / 2) + ox
                cy = int(y + h / 2) + oy
            best = {
                "cx": cx,
                "cy": cy,
                "bbox": (x + ox, y + oy, w, h),
                "area": float(area),
                "color": color,
            }
    return best


# 4. 救援转盘区：抓取时机判定
def judge_turntable_grasp(
    target: Optional[dict],
    history: deque,
    ref_x: int,
    tol_x: int = 25,
    max_speed: float = 4.0,
    stable_frames: int = 3,
) -> dict:
    """
    结合质心位置与连续帧水平速度判定转盘圆台是否进入抓取窗且静止稳定。
    参数: target track_turntable_target的返回值; history 外部维护的deque历史队列; ref_x 抓取基准X; tol_x 容差像素; max_speed 静止速度阈值; stable_frames 连续稳定帧数
    返回: {'ready':bool, 'state':'lost'|'off_center'|'stabilizing'|'moving'|'ready', 'dx':int, 'vx':float}
    """
    if target is None:
        history.clear()
        return {"ready": False, "state": "lost", "dx": 0, "vx": 0.0}

    cx = int(target["cx"])
    dx = cx - int(ref_x)
    vx = float(cx - history[-1]) if len(history) >= 1 else 0.0
    history.append(cx)
    while len(history) > stable_frames + 1:
        history.popleft()

    if abs(dx) > tol_x:
        return {"ready": False, "state": "off_center", "dx": dx, "vx": round(vx, 2)}

    if len(history) < stable_frames:
        return {"ready": False, "state": "stabilizing", "dx": dx, "vx": round(vx, 2)}

    # 检查最近连续帧的水平位移是否均小于静止阈值
    recent = list(history)[-stable_frames:]
    speeds = [abs(recent[i] - recent[i - 1]) for i in range(1, len(recent))]
    if all(s <= max_speed for s in speeds):
        return {"ready": True, "state": "ready", "dx": dx, "vx": round(vx, 2)}
    return {"ready": False, "state": "moving", "dx": dx, "vx": round(vx, 2)}


# 5. 物料安置区：红/蓝/黑圆圈识别
def detect_placement_circle(
    frame: np.ndarray,
    color: str,
    roi: Optional[Tuple[int, int, int, int]] = None,
    hsv_config: Optional[Dict[str, Tuple[List[int], List[int]]]] = None,
    ref_x: Optional[int] = None,
    min_area: float = 1500,
    max_area: float = 100000,
    min_circularity: float = 0.55,
) -> Optional[dict]:
    """
    识别物料安置区目标颜色(red/blue/black)圆圈，优先返回离 ref_x 最近的圆心。
    参数: frame BGR帧; color 颜色名; roi 可选裁剪区; hsv_config 自定义阈值; ref_x 参考X; min/max_area 面积范围; min_circularity 最小圆形度
    返回: {'cx','cy','radius','area','circularity','color'}（全图坐标），未找到返回 None
    """
    sub, ox, oy = _crop_roi(frame, roi)
    target_x = (frame.shape[1] // 2) if ref_x is None else int(ref_x)

    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    low, high = _get_hsv_range(color, hsv_config)
    mask = _build_hsv_mask(hsv, low, high, _KERNEL_5)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        ratio = w / float(h) if h > 0 else 0.0
        if not (0.65 <= ratio <= 1.55):
            continue
        circ = _contour_circularity(cnt, area)
        if circ < min_circularity:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(cnt)
        candidates.append(
            {
                "cx": int(cx) + ox,
                "cy": int(cy) + oy,
                "radius": int(r),
                "area": float(area),
                "circularity": round(circ, 3),
                "color": color,
            }
        )

    if not candidates:
        return None
    return min(candidates, key=lambda c: abs(c["cx"] - target_x))


# 6. 物料安置区：圈内小球检测与清空复检
def detect_ball_in_circle(
    frame: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    inner_ratio: float = 0.80,
    min_ball_area: float = 80,
    diff_thresh: float = 28.0,
) -> dict:
    """
    检测安置圆圈内部是否存在小球（基于圈内与圆环边缘的 Lab 色差），用于引导移出与清空复检。
    参数: frame BGR帧; cx/cy/radius 安置圆圈参数; inner_ratio 内缩检测半径比例; min_ball_area 最小球面积; diff_thresh Lab色差阈值
    返回: {'has_ball':bool, 'bx':int|None, 'by':int|None, 'dx':int, 'dy':int, 'area':float}
    """
    empty = {"has_ball": False, "bx": None, "by": None, "dx": 0, "dy": 0, "area": 0.0}
    h, w = frame.shape[:2]
    r_in = max(5, int(radius * inner_ratio))

    x1, y1 = max(0, cx - r_in), max(0, cy - r_in)
    x2, y2 = min(w, cx + r_in), min(h, cy + r_in)
    if x2 - x1 < 10 or y2 - y1 < 10:
        return empty

    patch = frame[y1:y2, x1:x2]
    ph, pw = patch.shape[:2]
    lcx, lcy = cx - x1, cy - y1

    # 构造内部圆形掩膜与外环背景掩膜（用圆环边缘中值作为圈底参考色）
    inner_mask = np.zeros((ph, pw), dtype=np.uint8)
    cv2.circle(inner_mask, (lcx, lcy), r_in, 255, -1)

    ring_mask = inner_mask.copy()
    cv2.circle(ring_mask, (lcx, lcy), max(2, int(r_in * 0.72)), 0, -1)

    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_pixels = lab[ring_mask == 255]
    if bg_pixels.size == 0:
        bg_pixels = lab[inner_mask == 255]
    if bg_pixels.size == 0:
        return empty

    bg_med = np.median(bg_pixels, axis=0)
    diff = np.linalg.norm(lab - bg_med, axis=2)

    fg = ((diff > diff_thresh) & (inner_mask == 255)).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, _KERNEL_3)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, _KERNEL_3)

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_ball_area = math.pi * r_in * r_in * 0.65

    best = None
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_ball_area or area > max_ball_area:
            continue
        if _contour_circularity(cnt, area) < 0.40:
            continue
        if best is None or area > best["area"]:
            (bx, by), _ = cv2.minEnclosingCircle(cnt)
            gbx, gby = int(bx) + x1, int(by) + y1
            best = {
                "has_ball": True,
                "bx": gbx,
                "by": gby,
                "dx": gbx - cx,
                "dy": gby - cy,
                "area": float(area),
            }
    return best if best is not None else empty
