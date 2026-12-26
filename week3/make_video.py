import cv2
from ultralytics import YOLO

# 加载模型
model = YOLO('yolov8n.pt')
# 打开摄像头
cap = cv2.VideoCapture(0)
#获得摄像头的宽和高
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
# 定义视频写入器，20帧/秒，视频尺寸为摄像头尺寸
writer = cv2.VideoWriter('detect_video.mp4',
                         cv2.VideoWriter_fourcc(*'mp4v'), 20, (w, h))
#无限循环一遍遍的处理每一帧
while True:
    #读取每一帧画面，如果没有画面，也就是返回的ret为False，就跳出死循环
    ret, frame = cap.read()
    if not ret:
        break
    # 对每一帧画面进行检测，取出所有框的坐标，转换为numpy数组
    for b in model(frame)[0].boxes.xyxy.numpy():
        #把每一个框的坐标转换为整数
        x1, y1, x2, y2 = [int(v) for v in b]
        #根据坐标在图上绘制矩形
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    #调用方法把画好框的画面写入视频文件
    writer.write(frame)
    #显示当前画面，窗口名称为det
    cv2.imshow('det', frame)
    #过滤高位干扰，只保留低8位，判断是否按下了q键
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

#释放摄像头
cap.release()
#关闭视频写入器，给视频文件封口
writer.release()
#关闭所有窗口
cv2.destroyAllWindows()
