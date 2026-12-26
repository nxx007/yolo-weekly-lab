from ultralytics import YOLO

#导入权重
model = YOLO('yolov8n.pt')

#加载图片
results = model('E:\\Python\\Lib\\site-packages\\ultralytics\\assets\\bus.jpg')

#显示结果
results[0].show()

#保存结果
results[0].save()

