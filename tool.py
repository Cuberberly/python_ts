import cv2
import numpy as np
import math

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
