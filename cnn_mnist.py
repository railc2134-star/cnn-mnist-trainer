import torch
import torch.nn as nn
from torchvision import datasets, transforms
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(in_channels=1 ,out_channels=32 ,kernel_size=3)
        self.conv2=nn.Conv2d(in_channels=32 ,out_channels=64 ,kernel_size=3)
        self.pool = nn.MaxPool2d(2)
        self.agent=nn.Linear(1600,64)
        self.dropout=nn.Dropout(0.3)
        self.boss=nn.Linear(64,10)
    def forward(self ,x):
       x=self.pool(torch.relu(self.conv1(x)))
       x=self.pool(torch.relu(self.conv2(x)))
       x = x.flatten(1)
       x=self.agent(x)
       x =self.dropout(torch.relu(x))
       x=self.boss(x)
       return x
brain=CNN()
creation = nn.CrossEntropyLoss()
edit=torch.optim.Adam(brain.parameters(), lr =0.001)
train_data = datasets.MNIST(root='data', train=True, download=True, transform=transforms.ToTensor())
test_data = datasets.MNIST(root='data', train=False, download=True, transform=transforms.ToTensor())
train_loader = torch.utils.data.DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_data, batch_size=64)
for epoch in range(2):
    for photo,labels in train_loader:
        edit.zero_grad()
        outpute=brain(photo)
        loss=creation(outpute ,labels)
        loss.backward()
        edit.step()
    if epoch %2 == 0 :
        print(f"epoch{epoch}|loss {loss}")
correct=0
total=0
with torch.no_grad():
    for pic , labels in test_loader:
        outpute=brain(pic)
        predict = torch.argmax(outpute, dim=1)
        correct +=(predict==labels).sum().item()
        total += labels.size(0)
print(f"Accuracy: {100 * correct / total:.2f}%")
torch.save(brain.state_dict(),"brain2.pth")
print(f"brain is saved")