import cv2
from ultralytics import YOLO

#加载模型
model = YOLO('yolov8n.pt')
#打开视频文件
cap = cv2.VideoCapture('detect_video.mp4')
#设置读取的帧为第13帧
cap.set(cv2.CAP_PROP_POS_FRAMES, 13) 
#读取帧画面，ret判断是否成功，frame是帧画面
ret, frame = cap.read()
#释放视频文件
cap.release()

#对第一帧画面进行检测
boxes = model(frame)[0].boxes
#如果检测到了框目标 
if len(boxes) > 0:
    #遍历所有框目标
    for i, b in enumerate(boxes.xyxy.numpy()):
        #把每一个框的坐标转换为整数
        x1, y1, x2, y2 = [int(v) for v in b]
        #获得第i个框的置信度并打印
        conf = boxes.conf[i].item()
        print(f'目标{i}: ({x1},{y1},{x2},{y2})  置信度={conf:.3f}')
else:
    print('这一帧没有检测到目标')
