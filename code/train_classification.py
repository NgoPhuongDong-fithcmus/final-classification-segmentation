import os, torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data_dir = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/data/FracAtlas/classification"

transform = transforms.Compose([
    transforms.Grayscale(1),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5],[0.5])
])

train_ds = datasets.ImageFolder(os.path.join(data_dir,"train"), transform)
val_ds   = datasets.ImageFolder(os.path.join(data_dir,"val"), transform)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=32)

model = models.resnet18(pretrained=True)
model.conv1 = nn.Conv2d(1,64,7,2,3,bias=False)
model.fc = nn.Linear(model.fc.in_features,2)
model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

best_acc = 0
for epoch in range(20):
    model.train()
    for x,y in train_loader:
        x,y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()

    model.eval()
    correct,total = 0,0
    with torch.no_grad():
        for x,y in val_loader:
            x,y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            correct += (pred==y).sum().item()
            total += y.size(0)

    acc = correct/total
    print(f"Epoch {epoch+1} | Val Acc = {acc:.4f}")
    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(),"E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/model/best_cls_model.pth")

print("DONE classification")
