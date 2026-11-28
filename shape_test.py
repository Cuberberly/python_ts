import cv2
import numpy as np



def shape_type_step (gray, cx, cy, R) :

    h, w = gray.shape

    #范围

    t = np.arange(0.2 * R, 0.8* R, 1.0)

    jump, ratio = 0, 0.0

    for deg in (0, 45, 90, 135):
        a = np.deg2rad(deg)
        xs = np.rint(cx + t * np.cos(a)).astype(int)
        ys = np.rint(cy + t * np.sin(a)).astype(int)

        xs = np.clip(xs, 0, w - 1)
        ys = np.clip(ys, 0, h - 1)

        d = np.abs(np.diff(gray[ys, xs].astype(np.int16)))

        if len(d) < 2:
            continue

        ratio = max(ratio, float(d.max() / (np.median(d) + 2.0)))

    return ratio



    
def shape_type(frame, low, high) :
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


    mask = cv2.inRange(hsv, np.array(low), np.array(high))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    results = dict()

    for c in cnts:

        #面积筛
        if cv2.contourArea(c) < 5000:
            continue


        #半径筛
        (cx, cy), R = cv2.minEnclosingCircle(c)
        if R < 40 :
            continue   

        ratio = shape_type_step(gray, cx, cy, R)

        #ratio梯度比

        label = "frustum" 
        if ratio < 4 :
            label = "sphere"


        results[(int(cx),int(cy))] = label

    return results


# look = [
#     ("red",   [0,   110, 50],  [8,  255, 255]),
#     ('red2',[165,110,50],[180,255,255]),
#     ('black',[0,0,0],[180,90,70]),
#     ("green", [40,   70,  70], [85,  255, 255]),
#     ("light_blue", [85, 80, 100], [105, 255, 255]),
#     ("dark_blue",  [105, 100, 40], [130, 255, 255]),]


cap = cv2.VideoCapture(0)

while True :
    ret,frame = cap.read()

    if not ret :
        break

    use = shape_type(frame, [90, 80, 100], [105, 255, 255])

    if len(use) > 0 :

        for (x, y), label in use.items():
            cv2.putText(frame, label, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,0.6, (0, 255, 0), 1, cv2.LINE_AA)

         
    else :
        pass

    cv2.imshow('video',frame)

    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()