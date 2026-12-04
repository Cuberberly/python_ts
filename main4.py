import time
from tool import open_camera,wc_scanner,yolo_find,read,find_nearest_circle
from rknnlite.api import RKNNLite
import serial
import numpy


#初始化串口，摄像头
ser = serial.Serial(port='/dev/ttyS1',baudrate = 115200,timeout= 0.1)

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

    if None :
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
t1_goal = t1_dict[datas[0]]
t2_goal = t1_dict[datas[1]]
t3_goal = t1_dict[datas[2]]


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
assert rk.load_rknn("models/new_v3") == 0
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
        name = NET_NAMES[i[0][0]]
        num = len(s_num)
        cx = (i[0][1]+i[0][3])//2

        if name in s_num :
            pass
            if cx == 320 and name == t1_goal :
                ser.write("T".encode("utf_8"))
        else :
            for i in t1_dict_use :
                if i == name :
                    if dict[i] == 9 :
                        s_num.append(name)
                    else :
                        num = dict[i]
                        dict[i] = num + 1




num = len(s_num)
if num == 2 :
    ser.write("T".encode("utf_8"))
elif num == 3 :
    ser.write("B".encode("utf_8"))
    t1_goal_use = s_num[1]
    #找的二个球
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

            if name == t1_goal_use and 300< cx <340 :
                ser.write("T".encode("utf_8"))
                break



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
                        if dict[i] == 9 :
                            s_num.append(name)
                        else :
                            num = dict[i]
                            dict[i] = num + 1

        if t1_goal_use != '' :
            break


    #找的二个球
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
    
                if name == t1_goal_use and 300< cx <340 :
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



#交互
while True :
    if read() == 'S' :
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
        num = numpy.adb(cx - last_cx)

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
    if read() == 'S' :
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
#找黑框
while True :
    cat,frame = cap.read()
    if not cat :
        continue

    center = find_nearest_circle(frame)
    cx,cy = center

    if 300< cx <340 :
        ser.write("T".encode("utf_8"))
        break



rk.release()
cap.release()