import time
from tool import open_camera,wc_scanner,yolo_find,read,find_nearest_circle,road_angle,find_contour,hsv_color_square
from rknnlite.api import RKNNLite
import serial
import numpy
import cv2


#初始化串口，摄像头
ser = serial.Serial(port='/dev/ttyS3',baudrate = 115200,timeout= 0.1)

while True :
    cap = open_camera(dev='/dev/video10', w=1280, h=720)
    for i in range(10) :
        ret,frame = cap.read()
        if ret :
            break
    if ret :
        break



#交互
while True :
    text = read(ser)
    if text == 'S' :
        break



#扫码
while True :
    ret,frame = cap.read()
    if not ret:
        continue

    data = wc_scanner(frame)

    if data is None :
        continue
    break



#交互
ser.write("L".encode("utf_8"))
cap.release()



#数据处理
datas = data.split('+')

t1_dict = {
    1:"blue_s",
    2:'green_s',
    3:'red_s'
}
t2_dict = {
    1:'red_t',
    2:'yellow_t',
    3:'green_t',
    4:'rblue_t',
    5:'blue_t',
    6:'black_t'
}
t3_dict = {
    1:"red_s",
    2:'blue_s',
    3:'black_s'  
}
t1_goal = t1_dict[int(datas[0])]
t2_goal = t2_dict[int(datas[1])]
t3_goal = t3_dict[int(datas[2])]


#初始化yolo模型，摄像头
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

rk = RKNNLite()
assert rk.load_rknn("models/new_v3.rknn") == 0
assert rk.init_runtime() == 0

while True :
    cap = open_camera(dev='/dev/video10', w=640, h=480)
    for i in range(10) :
        ret,frame = cap.read()
        if ret :
            break
    if ret :
        break



#交互
while True :
    text = read(ser)
    if text == 'S' :
        break



t1_dict_use = {
    "blue_s":0,
    'green_s':0,
    'red_s':0}
s_num = list()
t1_goal_use = ''

while True :
    if read(ser) == 'O':
        break

    cat,frame = cap.read()
    if not cat :
        continue

    s_data = yolo_find(frame, rk)
    if s_data == None :
        continue
    for i in s_data :
        name = NET_NAMES[i[0]]
        num = len(s_num)
        cx = (i[1]+i[3])//2

        if name in s_num :
            pass
            
            if 300< cx <340 and name == t1_goal :
                ser.write("T".encode("utf_8"))

        else :
            for i in t1_dict_use :
                if i == name :
                    if t1_dict_use[i] == 9 :
                        s_num.append(name)
                    else :
                        num = t1_dict_use[i]
                        t1_dict_use[i] = num + 1




num = len(s_num)
if num == 2 :
    ser.write("T".encode("utf_8"))
elif num == 3 :
    ser.write("B".encode("utf_8"))
    t1_goal_use = s_num[1]
else :
    ser.write("F".encode("utf_8"))
    t1_goal_use = ''

    #补完s_num
    while True :
        cat,frame = cap.read()
        if not cat :
            continue

        s_data = yolo_find(frame, rk)
        if s_data == None :
            continue
        for i in s_data :
            name = NET_NAMES[i[0]]
            num = len(s_num)
            cx = (i[1]+i[3])//2

            if num >= 2 :
                t1_goal_use = s_num[1]
                break

            if name not in s_num :
                for i in t1_dict_use :
                    if i == name :
                        if t1_dict_use[i] == 9 :
                            s_num.append(name)
                        else :
                            num = t1_dict_use[i]
                            t1_dict_use[i] = num + 1

        if t1_goal_use != '' :
            break


#找的二个球的位置
while True :
    cat,frame = cap.read()
    if not cat :
        continue

    s_data = yolo_find(frame, rk)
    if s_data == None :
        continue
    for i in s_data :
        name = NET_NAMES[i[0]]
        cx = (i[1]+i[3])//2

        if name == t1_goal_use :
            break

    if 300< cx <340 :
        ser.write("T".encode("utf_8"))
        break


#找黑桶的
t1_goal = 'black_b'
while True :
    if read(ser) == 'O':
        break
    cat,frame = cap.read()
    if not cat :
        continue

    s_data = yolo_find(frame, rk)
    if s_data == None :
        continue
    for i in s_data :
        name = NET_NAMES[i[0]]
        cx = (i[1]+i[3])//2

        if name == t1_goal and 300< cx <340 :
            ser.write("T".encode("utf_8"))
            break
    else :
        continue
    break



#交互
while True :
    if read(ser) == 'S' :
        break


#首次保护
cat,frame = cap.read()
s_data = yolo_find(frame, rk)    
for i in s_data :
    name = NET_NAMES[i[0]]
    if name == t2_goal :
        time.sleep(3)



#定位目标
last_cx = 10000
stabel_num = 0
while True :
    if read(ser) == 'O':
        break

    cat,frame = cap.read()
    if not cat :
        continue

    s_data = yolo_find(frame, rk)
    if s_data == None :
        continue
    for i in s_data :
        name = NET_NAMES[i[0]]
        if name != t2_goal :
            continue

        cx = (i[1]+i[3])//2
        num = numpy.abs(cx - last_cx)
        last_cx = cx

        if num <20 :
            stabel_num = stabel_num + 1
            break
        else :
            stabel_num = 0
            break

    if stabel_num >= 10 :
        ser.write("T".encode("utf_8"))
        break




#交互
while True :
    if read(ser) == 'S' :
        break



#找目标
while True :
    if read(ser) == 'O':
        break
    cat,frame = cap.read()
    if not cat :
        continue

    s_data = yolo_find(frame, rk)
    if s_data == None :
        continue
    for i in s_data :
        name = NET_NAMES[i[0]]
        num = len(s_num)
        cx = (i[1]+i[3])//2

        if name == t3_goal and  300< cx <340 :
            ser.write("T".encode("utf_8"))
            break
    else :
        continue
    break



#找黑框
while True :
    if read(ser) == 'O':
        break
    cat,frame = cap.read()
    if not cat :
        continue

    center = find_nearest_circle(frame)
    if center is None :  
        continue
    cx,cy = center

    if 300< cx <340 :
        ser.write("T".encode("utf_8"))
        break


#释放模型
rk.release()


#寻路
while True :

    cat,frame = cap.read()
    if not cat :
        continue

    road_date = road_angle(frame)

    if road_date == None :
        continue

    if road_date[1] :
        ser.write(f"{road_date[0]}".encode("utf_8"))

    target = find_contour(frame,[130, 255, 255],[100, 120, 60])

    if target is None :
        continue

    s = cv2.contourArea(target)
    if s >= 60000 :
        break



#寻终点
while True :

    cat,frame = cap.read()
    if not cat :
        continue

    road_date = hsv_color_square(frame,[130, 255, 255],[100, 120, 60])

    if road_date != None :
        ser.write(f"{road_date[0]-320}".encode("utf_8"))

        if road_date[2] <= 50000 :
            break




cap.release()

