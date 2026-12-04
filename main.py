import time
from tool import open_camera,wc_scanner,yolo_find
from rknnlite.api import RKNNLite
import serial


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
    line = ser.readline()     
    if not line:
        continue                    
    text = line.decode("ascii", "replace")
    if not text:
        continue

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

t1_goal = t1_dict[data[0]]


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
    line = ser.readline()     
    if not line:
        continue                    
    text = line.decode("ascii", "replace")
    if not text:
        continue

    if text == 'S' :
        break



t1_dict_use = {
    "blue_s":0,
    'green_s':0,
    'red_s':0}
s_num = list()

while True :
    cat,frame = cap.read()
    if not cat :
        continue

    s_data = yolo_find(frame, rk)
    if s_data == None :
        continue

    name = NET_NAMES[s_data[0]]
    num = len(s_num)
    cx = (s_data[1]+s_data[3])//2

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
                    dict[i] = dict[i] + 1
                    




    


















rk.release()
cap.release()