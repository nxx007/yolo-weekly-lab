import torch
import torchvision
from torchvision import transforms
from matplotlib import pyplot as plt

#1.定义数据
#1.1定义数据的处理方式
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307),(0.3081))
])

#1.2加载数据（加载训练数据和测试数据）
trainset = torchvision.datasets.MNIST(root='./data',train=True,download=True,transform=transform)
testset = torchvision.datasets.MNIST(root='./data',train=False,download=True,transform=transform)

#1.3创建数据加载器
#定义单次训练的数据量
batch_size = 64
#训练数据集加载器
train_loader = torch.utils.data.DataLoader(
    #数据集
    trainset,
    #单次训练数据量
    batch_size=batch_size,
    #是否打乱数据
    shuffle=True
)
#测试数据集加载器
test_loader = torch.utils.data.DataLoader(
    #数据集
    testset,
    #单次训练量
    batch_size=batch_size,
    #是否打乱
    shuffle=False
)

#1.4查看数据集的总数量
print(f'训练数据集的总数量：{len(trainset)}')
print(f'测试数据集的总数量：{len(testset)}')

#1.5显示数据
#定义函数，显示图像样本
def show_images(images,labels,nrows=3,ncols=3):
    #创建一个3*3的图像窗口
    fig,axes = plt.subplots(nrows,ncols)
    #遍历每一个子窗口
    for i,ax in enumerate(axes.flat):
        #显示每个子窗口图像
        ax.imshow(images[i].squeeze(),cmap='gray')
        #显示图像对应的标签
        ax.set_title(f'Label:{labels[i]}')
        #关闭坐标轴
        ax.axis('off')
    #调整子窗口之间的间距
    plt.tight_layout()
    #显示最终图像
    plt.show()

#获取一批次数据
#创建一个训练数据集迭代器
data_iter = iter(train_loader)
#获取一个批次的图像和标签
images,labels = next(data_iter)

#显示图像样本
show_images(images,labels)

#2.定义网络结构
from torch import nn

class CNN(nn.Module):
    #定义初始化方法
    def __init__(self):
        super().__init__()
        #定义网络结构
        #第1层卷积：1通道28*28 -> 32通道28*28（padding=1让卷积前后尺寸不变）
        self.conv1 = nn.Conv2d(1,32,3,padding=1)
        #第2层卷积：32通道14*14 -> 64通道14*14
        self.conv2 = nn.Conv2d(32,64,3,padding=1)
        #池化层：把尺寸减半，28*28 -> 14*14 -> 7*7
        self.pool = nn.MaxPool2d(2)
        #第1个全连接层：64*7*7 -> 128
        self.fc1 = nn.Linear(64*7*7,128)
        #第2个全连接层：128 -> 10（10个数字类别）
        self.fc2 = nn.Linear(128,10)

    #定义传播方法
    def forward(self,x):
        #网络前向传播
        #第1层卷积+池化+激活：28*28 -> 14*14
        x = self.pool(nn.functional.relu(self.conv1(x)))
        #第2层卷积+池化+激活：14*14 -> 7*7
        x = self.pool(nn.functional.relu(self.conv2(x)))
        #把特征图展平成向量：64*7*7=3136
        x = x.view(x.size(0),-1)
        #第1个全连接层+激活
        x = nn.functional.relu(self.fc1(x))
        #第2个全连接层，输出10个类别的得分
        x = self.fc2(x)

        return x

#3.训练准备
#控制设备
device = 'cuda' if torch.cuda.is_available() else 'cpu'
#创建模型在指定设备上
model = CNN().to(device)
#打印网络结构，看看有多少层
print(model)

from torch import optim
#创建优化器，优化每次学习率的值
optimizer = optim.Adam(model.parameters(),lr=0.001)
#创建损失函数
criterion = nn.CrossEntropyLoss()

#4.定义函数，测试模型在测试集上的准确率
def test(model,loader,device):
    #评估模式
    model.eval()

    #总样本数
    total = 0
    #正确的样本数
    correct = 0

    with torch.no_grad():
        for images,labels in loader:
            #迁移数据
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _,predicted = torch.max(outputs.data,1)

            #统计总样本数
            total += labels.size(0)
            #统计正确样本数
            correct += (predicted == labels).sum().item()

    return 100*correct/total

#5.开始训练
#训练10轮
num_epochs = 10
#记录每一轮的损失和准确率，用来画训练曲线
history_loss = []
history_train_acc = []
history_test_acc = []

for epoch in range(num_epochs):
    #训练模式
    model.train()
    #损失初始化
    running_loss = 0.0
    #本轮的损失
    epoch_loss = 0.0
    #每一批的平均损失
    batch_loss = 0.0
    #正确的样本数
    correct = 0
    #总样本数
    total = 0

    for i,(images,labels) in enumerate(train_loader):

        #数据迁移
        images = images.to(device)
        labels = labels.to(device)

        #清空梯度，避免影响当前批次的迭代
        optimizer.zero_grad()
        #让模型学习数据的规律并输出结果
        outputs = model(images)
        #计算损失
        loss = criterion(outputs,labels)

        #如果数据预测的不准，就开始计算梯度更新参数
        #反向传播，计算梯度
        loss.backward()
        #根据计算的梯度更新参数
        optimizer.step()

        running_loss += loss.item()
        #累加这一批的总损失
        epoch_loss += loss.item() * images.size(0)
        #累加每一批的平均损失，用来检查统计口径
        batch_loss += loss.item()

        #统计本轮训练正确的样本数
        _,predicted = torch.max(outputs.data,1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        #每100次打印一次损失值
        if i%100 == 99:
            print(f'轮次：[{epoch+1}/{num_epochs}]，步骤：[{i+1}/{len(train_loader)}] 损失：{running_loss/100:.4f}')
            running_loss = 0

    #本轮的平均损失
    train_loss = epoch_loss/total
    #本轮的训练集准确率
    train_acc = 100*correct/total
    #本轮结束，测一次测试集准确率
    test_acc = test(model,test_loader,device)

    #检查一下统计口径对不对：train_loss应该约等于每一批平均损失的平均值
    if abs(train_loss - batch_loss/len(train_loader)) > 0.01:
        raise ValueError('统计口径写错了：损失不是每个样本的平均值')
    #准确率要用百分数，训练和测试必须是一个口径
    if not (1 < train_acc <= 100) or not (1 < test_acc <= 100):
        raise ValueError('统计口径写错了：准确率应该用百分数表示')

    #把本轮的结果存起来，用来画曲线
    history_loss.append(train_loss)
    history_train_acc.append(train_acc)
    history_test_acc.append(test_acc)

    print(f'第[{epoch+1}/{num_epochs}]轮完成，训练损失：{train_loss:.4f}，训练集准确率：{train_acc:.2f}%，测试集准确率：{test_acc:.2f}%')

#6.测试模型
#测试模型的最终准确率
acc = test(model,test_loader,device)
print(f'准确率：{acc:.2f}%')

#7.画出训练曲线
#7.1准确率曲线
fig,ax2 = plt.subplots(figsize=(6,4))
ax2.plot(range(1,num_epochs+1),history_train_acc,'s-',color='orange',label='Train Accuracy')
ax2.plot(range(1,num_epochs+1),history_test_acc,'^-',color='blue',label='Test Accuracy')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.set_title('MNIST CNN Training Accuracy')
ax2.set_ylim(min(min(history_train_acc),min(history_test_acc))-2,100)
ax2.legend(loc='lower right')
ax2.grid(alpha=0.3)
fig.tight_layout()
fig.savefig('mnist_training_accuracy.png',dpi=150)
plt.close(fig)

#7.2损失和准确率画在一起
fig,ax1 = plt.subplots(figsize=(6,4))
ax1.plot(range(1,num_epochs+1),history_loss,'o-',color='red',label='Train Loss')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('MNIST CNN Training Curve')
ax2 = ax1.twinx()
ax2.plot(range(1,num_epochs+1),history_train_acc,'s-',color='orange',label='Train Accuracy')
ax2.plot(range(1,num_epochs+1),history_test_acc,'^-',color='blue',label='Test Accuracy')
ax2.set_ylabel('Accuracy (%)')
ax2.set_ylim(min(min(history_train_acc),min(history_test_acc))-2,100)
ax1.grid(alpha=0.3)
fig.legend(loc='center')
fig.tight_layout()
fig.savefig('mnist_training_curve.png',dpi=150)
plt.close(fig)

print('训练曲线已保存为：mnist_training_curve.png 和 mnist_training_accuracy.png')
