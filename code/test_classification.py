# import os
# import cv2
# import torch
# import numpy as np
# from torchvision import transforms, models
# import torch.nn as nn

# # ================= CONFIG =================
# test_img_dir = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/data/FracAtlas/classification/test/test_image_classification"   # <-- folder ảnh test
# model_path = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/model/best_cls_model.pth"
# PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# save_dir = os.path.join(PROJECT_ROOT, "results_classification")

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # ================= TRANSFORM =================
# transform = transforms.Compose([
#     transforms.ToPILImage(),
#     transforms.Grayscale(1),
#     transforms.Resize((224,224)),
#     transforms.ToTensor(),
#     transforms.Normalize([0.5], [0.5])
# ])

# # ================= LOAD MODEL =================
# model = models.resnet18(pretrained=False)
# model.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
# model.fc = nn.Linear(model.fc.in_features, 2)

# model.load_state_dict(torch.load(model_path, map_location=device))
# model.to(device)
# model.eval()

# class_names = ["NON-FRACTURED", "FRACTURED"]

# # ================= INFERENCE =================
# os.makedirs(save_dir, exist_ok=True)

# for img_name in os.listdir(test_img_dir):
#     img_path = os.path.join(test_img_dir, img_name)
#     img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#     if img is None:
#         continue

#     input_tensor = transform(img).unsqueeze(0).to(device)

#     with torch.no_grad():
#         output = model(input_tensor)
#         prob = torch.softmax(output, dim=1)[0]
#         pred_class = torch.argmax(prob).item()
#         confidence = prob[pred_class].item() * 100

#     label = class_names[pred_class]

#     # ====== VẼ KẾT QUẢ ======
#     vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
#     text = f"{label} ({confidence:.1f}%)"

#     color = (0, 255, 0) if label == "NON-FRACTURED" else (0, 0, 255)
#     cv2.putText(vis, text, (20, 40),
#                 cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

#     cv2.imwrite(os.path.join(save_dir, img_name), vis)

#     print(f"{img_name}: {label} ({confidence:.1f}%)")

# print("\n✅ DONE TEST CLASSIFICATION")
# print(f"👉 Results saved at: {save_dir}")


# import torch
# import torch.nn as nn
# from torchvision import datasets, transforms, models
# from torch.utils.data import DataLoader

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# test_dir = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/data/FracAtlas/classification/test"
# model_path = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/model/best_cls_model.pth"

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

# test_ds = datasets.ImageFolder(test_dir, transform)
# test_loader = DataLoader(test_ds, batch_size=32)

# model = models.resnet18(pretrained=False)
# model.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
# model.fc = nn.Linear(model.fc.in_features, 2)

# model.load_state_dict(torch.load(model_path, map_location=device))

# model.to(device)
# model.eval()

# correct = 0
# total = 0

# with torch.no_grad():
#     for x,y in test_loader:
#         x,y = x.to(device), y.to(device)
#         pred = model(x).argmax(1)
#         correct += (pred == y).sum().item()
#         total += y.size(0)

# acc = correct / total
# print(f"✅ TEST ACCURACY = {acc:.4f}")


import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# ================= CONFIG =================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

test_dir = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/data/FracAtlas/classification/test"
model_path = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/model/best_cls_model.pth"

# ================= TRANSFORM (GIỐNG TRAIN) =================
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std =[0.229, 0.224, 0.225]
    )
])

# ================= DATA =================
test_ds = datasets.ImageFolder(test_dir, transform=transform)
test_loader = DataLoader(
    test_ds,
    batch_size=32,
    shuffle=False,
    num_workers=0   # tránh lỗi Windows
)

# ================= MODEL =================
model = models.resnet34(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)

model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# ================= EVAL =================
correct = 0
total = 0

with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)

acc = correct / total
print(f"✅ TEST ACCURACY = {acc:.4f}")
