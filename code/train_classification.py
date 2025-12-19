# import os, torch
# import torch.nn as nn
# import torch.optim as optim
# from torchvision import datasets, transforms, models
# from torch.utils.data import DataLoader

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# data_dir = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/data/FracAtlas/classification"

# transform = transforms.Compose([
#     transforms.Grayscale(1),
#     transforms.Resize((224,224)),
#     transforms.ToTensor(),
#     transforms.Normalize([0.5],[0.5])
# ])

# train_ds = datasets.ImageFolder(os.path.join(data_dir,"train"), transform)
# val_ds   = datasets.ImageFolder(os.path.join(data_dir,"val"), transform)

# train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
# val_loader   = DataLoader(val_ds, batch_size=32)

# model = models.resnet18(pretrained=True)
# model.conv1 = nn.Conv2d(1,64,7,2,3,bias=False)
# model.fc = nn.Linear(model.fc.in_features,2)
# model.to(device)

# criterion = nn.CrossEntropyLoss()
# optimizer = optim.Adam(model.parameters(), lr=1e-3)

# best_acc = 0
# for epoch in range(20):
#     model.train()
#     for x,y in train_loader:
#         x,y = x.to(device), y.to(device)
#         optimizer.zero_grad()
#         loss = criterion(model(x), y)
#         loss.backward()
#         optimizer.step()

#     model.eval()
#     correct,total = 0,0
#     with torch.no_grad():
#         for x,y in val_loader:
#             x,y = x.to(device), y.to(device)
#             pred = model(x).argmax(1)
#             correct += (pred==y).sum().item()
#             total += y.size(0)

#     acc = correct/total
#     print(f"Epoch {epoch+1} | Val Acc = {acc:.4f}")
#     if acc > best_acc:
#         best_acc = acc
#         torch.save(model.state_dict(),"E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/model/best_cls_model.pth")

# print("DONE classification")


# import os
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torchvision import datasets, transforms, models
# from torch.utils.data import DataLoader

# # ================= CONFIG =================
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# data_dir = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/data/FracAtlas/classification"
# save_model = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/model/best_cls_model.pth"

# BATCH_SIZE = 32
# PHASE1_EPOCHS = 8
# PHASE2_EPOCHS = 40

# # ================= TRANSFORMS =================
# train_tf = transforms.Compose([
#     transforms.Grayscale(num_output_channels=3),   # ⚠️ giữ 3 channel cho ResNet
#     transforms.Resize((224, 224)),
#     transforms.RandomHorizontalFlip(p=0.5),
#     transforms.RandomRotation(10),
#     transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
#     transforms.ToTensor(),
#     transforms.Normalize(
#         mean=[0.485, 0.456, 0.406],
#         std =[0.229, 0.224, 0.225]
#     )
# ])

# val_tf = transforms.Compose([
#     transforms.Grayscale(num_output_channels=3),
#     transforms.Resize((224, 224)),
#     transforms.ToTensor(),
#     transforms.Normalize(
#         mean=[0.485, 0.456, 0.406],
#         std =[0.229, 0.224, 0.225]
#     )
# ])

# # ================= DATASET =================
# train_ds = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_tf)
# val_ds   = datasets.ImageFolder(os.path.join(data_dir, "val"),   transform=val_tf)

# train_loader = DataLoader(
#     train_ds,
#     batch_size=BATCH_SIZE,
#     shuffle=True,
#     num_workers=0      # ✅ QUAN TRỌNG: tránh lỗi Windows
# )

# val_loader = DataLoader(
#     val_ds,
#     batch_size=BATCH_SIZE,
#     shuffle=False,
#     num_workers=0
# )

# # ================= MODEL =================
# model = models.resnet34(weights=models.ResNet18_Weights.IMAGENET1K_V1)
# model.fc = nn.Linear(model.fc.in_features, 2)
# model.to(device)

# # ================= LOSS & OPT =================
# criterion = nn.CrossEntropyLoss()

# # 🔒 FREEZE BACKBONE (PHASE 1)
# for p in model.parameters():
#     p.requires_grad = False
# for p in model.fc.parameters():
#     p.requires_grad = True

# optimizer = optim.Adam(model.fc.parameters(), lr=3e-4)

# scheduler = optim.lr_scheduler.ReduceLROnPlateau(
#     optimizer, mode="max", factor=0.5, patience=3
# )

# best_acc = 0.0

# # ================= PHASE 1 =================
# print("🔵 PHASE 1: Train classifier head")

# for epoch in range(PHASE1_EPOCHS):
#     model.train()
#     for x, y in train_loader:
#         x, y = x.to(device), y.to(device)
#         optimizer.zero_grad()
#         loss = criterion(model(x), y)
#         loss.backward()
#         optimizer.step()

#     print(f"Phase1 Epoch {epoch+1}/{PHASE1_EPOCHS} done")

# # ================= PHASE 2 =================
# print("🟢 PHASE 2: Fine-tune full model")

# for p in model.parameters():
#     p.requires_grad = True

# optimizer = optim.Adam(model.parameters(), lr=1e-4)

# for epoch in range(PHASE2_EPOCHS):
#     model.train()
#     for x, y in train_loader:
#         x, y = x.to(device), y.to(device)
#         optimizer.zero_grad()
#         loss = criterion(model(x), y)
#         loss.backward()
#         optimizer.step()

#     # ===== VALIDATION =====
#     model.eval()
#     correct, total = 0, 0
#     with torch.no_grad():
#         for x, y in val_loader:
#             x, y = x.to(device), y.to(device)
#             pred = model(x).argmax(1)
#             correct += (pred == y).sum().item()
#             total += y.size(0)

#     acc = correct / total
#     print(f"Epoch {epoch+1}/{PHASE2_EPOCHS} | Val Acc = {acc:.4f}")

#     scheduler.step(acc)

#     if acc > best_acc:
#         best_acc = acc
#         torch.save(model.state_dict(), save_model)
#         print(f"🏆 New best model saved! Acc = {best_acc:.4f}")

# print("\n✅ DONE TRAIN CLASSIFICATION")
# print(f"🏆 BEST VAL ACC = {best_acc:.4f}")
# print(f"📦 Model saved at: {save_model}")

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from collections import Counter

# ================= CONFIG =================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data_dir = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/data/FracAtlas/classification"
save_model = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/model/best_cls_model.pth"

# ================= TRANSFORMS =================
train_tf = transforms.Compose([
    transforms.Grayscale(3),
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std =[0.229, 0.224, 0.225]
    )
])

val_tf = transforms.Compose([
    transforms.Grayscale(3),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std =[0.229, 0.224, 0.225]
    )
])

# ================= DATA =================
train_ds = datasets.ImageFolder(os.path.join(data_dir, "train"), train_tf)
val_ds   = datasets.ImageFolder(os.path.join(data_dir, "val"), val_tf)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_ds, batch_size=32, num_workers=0)

# ================= CLASS WEIGHT =================
counter = Counter(train_ds.targets)
print("Class distribution:", counter)

# class 0 = NON-FRACTURED, class 1 = FRACTURED
weights = torch.tensor([
    1.0,
    counter[0] / counter[1]
]).to(device)

criterion = nn.CrossEntropyLoss(weight=weights)

# ================= MODEL =================
model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, 2)
model.to(device)

# ================= OPTIM =================
optimizer = optim.Adam(model.parameters(), lr=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', factor=0.5, patience=3
)

# ================= TRAIN =================
best_acc = 0
epochs = 30

for epoch in range(epochs):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()

    # ---------- VALIDATION ----------
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    acc = correct / total
    print(f"Epoch {epoch+1:02d} | Val Acc = {acc:.4f}")
    scheduler.step(acc)

    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(), save_model)
        print("  🔥 Saved new best model")

print("\n✅ DONE TRAINING")
print("🏆 BEST VAL ACC =", round(best_acc, 4))

