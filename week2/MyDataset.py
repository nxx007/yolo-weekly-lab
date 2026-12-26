
import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms


class MyDataset(Dataset):
    
    #初始化，创建地址对列表samples，存放图片和标签的地址，定义数据的处理方式
    def __init__(self, img_dir, lbl_dir):

        #把传进来的路径赋值到对象自己身上
        self.img_dir = img_dir
        self.lbl_dir = lbl_dir

        #路径地址对列表
        self.samples = []
        #循环填写 samples
        for f in sorted(os.listdir(img_dir)):
            #图片的名字
            stem = os.path.splitext(f)[0]
            #标签路径
            lbl_path = os.path.join(lbl_dir,stem+'.txt')
            #判断标签路径在不在
            if os.path.exists(lbl_path):
                #在的话就把这一项对应的图片和标签地址添加进samples列表
                self.samples.append((os.path.join(img_dir,f),lbl_path))

        #数据的处理方式
        self.transform = transforms.Compose([
            #统一图片像素
            transforms.Resize((640,640)),
            #转换为张量
            transforms.ToTensor()
        ])

    def __len__(self):
        # 返回配对成功的样本数，也就是samples列表的长度
        return len(self.samples)

    #获取图片，返回图片和图片信息字典
    def __getitem__(self, index):
        #获取路径
        img_path, lbl_path = self.samples[index]

        #读图
        #打开图片，统一成3通道
        img = Image.open(img_path).convert('RGB')
        #记录尺寸
        w,h = img.size
        #对图片进行处理
        img = self.transform(img)

       #创建两个数组，存类别和位置
        boxes, labels = [], []
        #打开标签文件
        with open(lbl_path,encoding='utf-8') as fp:
            #逐行读取标签文件内容
            for line in fp:
                #去掉每行首尾的空白
                line = line.strip()
                if not line:
                    continue    #空行跳过，继续读取下一行
                #按空白切开每行的5个数据
                v = line.split()
                #第一个类别数据放进labels里
                labels.append(int(v[0]))
                #剩下的4个放进boxes数组
                boxes.append([float(x) for x in v[1:5]])

       
        #如果boxes里面有东西，不为空
        if boxes:
            #把列表变成张量
            boxes = torch.tensor(boxes,dtype=torch.float32)
            labels = torch.tensor(labels,dtype=torch.int64)
        else:   #如果列表里没有数据，就造一个全为0的张量
            boxes = torch.zeros((0,4),dtype=torch.float32)
            labels = torch.zeros((0,),dtype=torch.int64)

        return img,{
            'boxes':boxes,
            'labels':labels,
            'ori_size': torch.tensor([w, h], dtype=torch.float32),
            'img_path':img_path
        }


#整理函数，把getitem的返回值打包
def collate_fn(batch):
        #把batch拆分，同类数据放在一起。batch = [(img₁, target₁),(img₂, target₂),(img₃, target₃),(img₄, target₄)]
        imgs,targets = zip(*batch)
        #合并四个图片张量，一次处理四张图片，新维度dim放在0索引位置
        imgs = torch.stack(imgs,dim=0)
        #返回合并后的图片张量和标签列表
        return imgs,list(targets)


#记录文件位置
BASE = os.path.dirname(os.path.abspath(__file__))
#图片路径
IMG_DIR = os.path.join(BASE, 'data', 'my_text', 'images')
#标签路径
LBL_DIR = os.path.join(BASE, 'data', 'my_text', 'labels')
#创建类实例化对象
ds = MyDataset(IMG_DIR,LBL_DIR)

print('样本数：', ds.__len__())     

#调用__getitem__方法，返回图像和信息字典
img, tgt = MyDataset.__getitem__(ds, 0)
#打印数据形状
print('图片形状：', tuple(img.shape))            
print('boxes：', tuple(tgt['boxes'].shape))     
print('labels：', tuple(tgt['labels'].shape))   
 
loader = DataLoader(ds, batch_size=4, shuffle=True, collate_fn=collate_fn)

#从加载器里取包                 
for imgs, tgts in loader:
    print('一个 batch：', tuple(imgs.shape), '样本数：', len(tgts))   
    break