import os
import cv2

# 路径都以脚本所在文件夹为基准
BASE = os.path.dirname(os.path.abspath(__file__))
#图片的路径
IMG_DIR = os.path.join(BASE, 'data', 'my_text', 'images')
#标签的路径
LBL_DIR = os.path.join(BASE, 'data', 'my_text', 'labels')
#输出数据存放位置
OUT_DIR = os.path.join(BASE, 'output', 'vis')


#读类别表：classes.txt 每行一个类名，返回列表，顺序就是类别ID
def load_classes():
    #拼出类别标签的路径
    path = os.path.join(LBL_DIR,'classes.txt')
    #打开文件
    with open(path,encoding='utf-8') as f:
        #创建一个名为names的列表，收取类别文件里每一行的数据，去掉两头的空白。前提：不是空行
        names = [line.strip() for line in f if line.strip()]
    #返回这个列表
    return names

#反归一化：把比例全部换成像素
def denormalize(box, W, H):
    #解包，把每个元素拿出来
    xc,yc,w,h = box
    #计算像素位置，左上角和右下角
    x1 = (xc - w / 2) * W
    y1 = (yc - h / 2) * H
    x2 = (xc + w / 2) * W
    y2 = (yc + h / 2) * H
    #返回计算结果
    return x1,y1,x2,y2

#调用读类方法，生成类别列表
classes = load_classes()

#开始给每个图片画框
#遍历标签文件夹每个文件的名字，排序，把标签文件夹里的文件名全列出来
for name in sorted(os.listdir(LBL_DIR)):
    #以txt结尾的和 classes 文件放行，其他的拦下
    if not name.endswith('.txt') or name == 'classes.txt':
        continue
    #去文件名后缀
    stem = name[:-4]

    #拿着文件名去图片库找对应的图片路径
    img_path = os.path.join(IMG_DIR,stem+'.jpg')
    #读取图片
    img = cv2.imread(img_path)

    #记录图片的高和宽
    h,w = img.shape[:2]

    n = 0  # 这张图片画框的数量
    #打开这张图片对应的标签文件
    with open(os.path.join(LBL_DIR, name), encoding='utf-8') as f:
        #逐行遍历标签
        for line in f:
            #去掉两边空白
            line = line.strip()
            #跳过空白行
            if not line:
                continue
            #按空格分开一行标签里的每个元素
            v = line.split()

            #记录类别ID
            cls_id = int(v[0])
            #记录归一化坐标
            box = [float(x) for x in v[1:5]]

            #调用反归一化方法
            x1,y1,x2,y2 = denormalize(box,w,h)
            #给像素取整
            x1,y1,x2,y2 = int(x1),int(y1),int(x2),int(y2)

            # 画框。颜色是绿色(0,255,0)，框线宽2个像素
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            # 写类别名称
            cname = classes[cls_id] if cls_id < len(classes) else str(cls_id)
            #把类别名写在框上
            cv2.putText(img, cname, (x1, max(y1-8, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            #框数加一
            n += 1

    #拼写输出路径
    out_path = os.path.join(OUT_DIR,stem+'_vis.jpg')
    #写出图片
    cv2.imwrite(out_path, img)
    #核对信息
    print(f'{stem}: 画了 {n} 个框 -> {out_path}')
