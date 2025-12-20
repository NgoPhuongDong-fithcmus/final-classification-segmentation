# import os
# import cv2
# import torch
# import torch.nn as nn
# from torchvision import transforms, models
# import torch.nn.functional as F
# from torch.utils.data import Dataset, DataLoader

# # ================= CONFIG =================
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# img_dir = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/demo_images"   # 🔥 folder ảnh trộn lẫn
# model_path = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/model/best_cls_model.pth"

# # ================= TRANSFORM =================
# transform = transforms.Compose([
#     transforms.ToPILImage(),
#     transforms.Grayscale(3),
#     transforms.Resize((224,224)),
#     transforms.ToTensor(),
#     transforms.Normalize(
#         mean=[0.485, 0.456, 0.406],
#         std =[0.229, 0.224, 0.225]
#     )
# ])

# # ================= DATASET =================
# class InferDataset(Dataset):
#     def __init__(self, img_dir, transform=None):
#         self.paths = [
#             os.path.join(img_dir, f)
#             for f in os.listdir(img_dir)
#             if f.lower().endswith(('.png','.jpg','.jpeg'))
#         ]
#         self.transform = transform

#     def __len__(self):
#         return len(self.paths)

#     def __getitem__(self, idx):
#         path = self.paths[idx]
#         img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
#         if img is None:
#             raise ValueError(f"Cannot read {path}")
#         if self.transform:
#             img = self.transform(img)
#         return img, os.path.basename(path)

# # ================= LOAD DATA =================
# dataset = InferDataset(img_dir, transform)
# loader = DataLoader(dataset, batch_size=16, shuffle=False)

# # ================= LOAD MODEL =================
# model = models.resnet50(weights=None)
# model.conv1 = nn.Conv2d(
#     1, 64, kernel_size=7, stride=2, padding=3, bias=False
# )
# model.fc = nn.Linear(model.fc.in_features, 2)
# model.load_state_dict(torch.load(model_path, map_location=device))
# model.to(device)
# model.eval()

# # ================= INFERENCE =================
# classes = ["fractured", "non_fractured"]

# print("🔍 START INFERENCE\n")

# with torch.no_grad():
#     for imgs, names in loader:
#         imgs = imgs.to(device)
#         logits = model(imgs)
#         probs = F.softmax(logits, dim=1)

#         for name, p in zip(names, probs):
#             nf, f = p.tolist()
#             label = "fractured" if f > nf else "non_fractured"
#             print(f"{name:25s} --> {label} (fracture_prob={f:.3f})")


import os
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from torch.utils.data import Dataset, DataLoader

# ================= CONFIG =================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

img_dir = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/demo_images"
model_path = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/model/best_cls_model.pth"

# ================= TRANSFORM (GIỐNG 100% TRAIN) =================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(1),          # 🔥 1 CHANNEL
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# ================= DATASET =================
class InferDataset(Dataset):
    def __init__(self, img_dir, transform=None):
        self.paths = [
            os.path.join(img_dir, f)
            for f in os.listdir(img_dir)
            if f.lower().endswith(('.png','.jpg','.jpeg'))
        ]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]

        # đọc grayscale 1 channel
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Cannot read {path}")

        if self.transform:
            img = self.transform(img)

        return img, os.path.basename(path)

# ================= LOAD DATA =================
dataset = InferDataset(img_dir, transform)
loader = DataLoader(dataset, batch_size=16, shuffle=False)

# ================= LOAD MODEL (GIỐNG 100% TRAIN) =================
model = models.resnet50(weights=None)

# 🔥 conv1 nhận 1 channel
model.conv1 = nn.Conv2d(
    in_channels=1,
    out_channels=64,
    kernel_size=7,
    stride=2,
    padding=3,
    bias=False
)

model.fc = nn.Linear(model.fc.in_features, 2)

model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# ================= INFERENCE =================
# class_to_idx: {'fractured': 0, 'non_fractured': 1}

print("🔍 START INFERENCE\n")

with torch.no_grad():
    for imgs, names in loader:
        imgs = imgs.to(device)

        # 🔍 DEBUG (có thể xoá sau)
        # print("IMG SHAPE:", imgs.shape)  # phải là [B, 1, 224, 224]

        logits = model(imgs)
        probs = F.softmax(logits, dim=1)

        for name, p in zip(names, probs):
            fracture_prob = p[0].item()   # 🔥 class 0 = fractured
            label = "fractured" if fracture_prob > 0.5 else "non_fractured"

            print(f"{name:25s} --> {label} (fracture_prob={fracture_prob:.3f})")
