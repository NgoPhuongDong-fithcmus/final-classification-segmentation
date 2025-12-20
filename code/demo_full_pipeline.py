# import os
# import cv2
# import json
# import torch
# import numpy as np
# from torchvision import models, transforms
# import torch.nn as nn
# from networks.net_factory import net_factory

# # ================== CONFIG ==================

# DEMO_IMG_DIR = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/demo_images"
# CLS_MODEL_PATH = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/model/best_cls_model.pth"
# SEG_MODEL_PATH = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/model/FracAtlas/Mean_Teacher_350_labeled/unet/iter_19600_dice_0.5554.pth"

# # OPTIONAL (nếu demo trên FracAtlas)
# COCO_JSON = "C:/Users/Admin/Downloads/archive/FracAtlas/Annotations/COCO JSON/COCO_fracture_masks.json"

# SAVE_DIR = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/demo_results"
# os.makedirs(SAVE_DIR, exist_ok=True)

# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # ================== TRANSFORMS ==================
# cls_tf = transforms.Compose([
#     transforms.ToPILImage(),
#     transforms.Grayscale(1),
#     transforms.Resize((224, 224)),
#     transforms.ToTensor(),
#     transforms.Normalize(
#         mean=[0.5],
#         std =[0.5]
#     )
# ])

# seg_tf = transforms.Compose([
#     transforms.ToPILImage(),
#     transforms.Grayscale(1),
#     transforms.Resize((256, 256)),
#     transforms.ToTensor()
# ])

# # ================== LOAD MODELS ==================
# print("🔹 Loading classification model...")
# cls_model = models.resnet50(pretrained=False)
# cls_model.conv1 = nn.Conv2d(
#     1, 64, kernel_size=7, stride=2, padding=3, bias=False
# )
# cls_model.fc = nn.Linear(cls_model.fc.in_features, 2)
# cls_model.load_state_dict(torch.load(CLS_MODEL_PATH, map_location=DEVICE))
# cls_model.to(DEVICE)
# cls_model.eval()

# print("🔹 Loading segmentation model...")
# seg_model = net_factory("unet", in_chns=1, class_num=2)
# seg_model.load_state_dict(torch.load(SEG_MODEL_PATH, map_location=DEVICE))
# seg_model.to(DEVICE)
# seg_model.eval()

# # ================== COCO LOAD (OPTIONAL) ==================
# coco_masks = {}
# if os.path.exists(COCO_JSON):
#     with open(COCO_JSON) as f:
#         coco = json.load(f)

#     id_to_name = {img["id"]: img["file_name"] for img in coco["images"]}
#     for ann in coco["annotations"]:
#         name = id_to_name[ann["image_id"]]
#         coco_masks.setdefault(name, []).append(ann["segmentation"])

# # ================== DICE ==================
# def dice_score(pred, gt):
#     smooth = 1e-5
#     inter = np.sum(pred * gt)
#     return (2*inter + smooth) / (np.sum(pred) + np.sum(gt) + smooth)

# # ================== MAIN PIPELINE ==================
# for img_name in os.listdir(DEMO_IMG_DIR):
#     img_path = os.path.join(DEMO_IMG_DIR, img_name)
#     img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#     if img is None:
#         continue

#     # ---------- CLASSIFICATION ----------
#     cls_input = cls_tf(img).unsqueeze(0).to(DEVICE)
#     with torch.no_grad():
#         out = cls_model(cls_input)
#         prob = torch.softmax(out, dim=1)[0]
#         cls_pred = torch.argmax(prob).item()
#         cls_conf = prob[cls_pred].item()

#     vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

#     if cls_pred == 0:
#         # NON-FRACTURED
#         text = f"NON-FRACTURED ({cls_conf*100:.1f}%)"
#         cv2.putText(vis, text, (20, 40),
#                     cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
#     else:
#         # ---------- SEGMENTATION ----------
#         seg_input = seg_tf(img).unsqueeze(0).to(DEVICE)
#         with torch.no_grad():
#             out = seg_model(seg_input)
#             prob_map = torch.softmax(out, dim=1)[0,1].cpu().numpy()

#         pred_mask = (prob_map > 0.2).astype(np.uint8)
#         pred_mask = cv2.resize(pred_mask, img.shape[::-1], interpolation=cv2.INTER_NEAREST)

#         vis[pred_mask == 1] = [0,0,255]

#         text = f"FRACTURED ({cls_conf*100:.1f}%)"
#         cv2.putText(vis, text, (20, 40),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

#         # ---------- DICE (nếu có GT) ----------
#         if img_name in coco_masks:
#             gt = np.zeros_like(img)
#             for seg in coco_masks[img_name]:
#                 poly = np.array(seg).reshape(-1,2).astype(np.int32)
#                 cv2.fillPoly(gt, [poly], 1)

#             d = dice_score(pred_mask, gt)
#             cv2.putText(vis, f"Dice: {d:.3f}", (20, 80),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 1)

#     cv2.imwrite(os.path.join(SAVE_DIR, img_name), vis)
#     print(f"✔ Processed {img_name}")

# print("\n✅ DEMO PIPELINE FINISHED")
# print(f"📂 Results saved at: {SAVE_DIR}")



import os
import cv2
import torch
import torch.nn as nn
import numpy as np
from torchvision import models, transforms
from networks.net_factory import net_factory

# =====================================================
# CONFIG – SỬA ĐƯỜNG DẪN CHO ĐÚNG MÁY BẠN
# =====================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEMO_IMG_DIR = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/demo_images"
CLS_MODEL_PATH = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/model/best_cls_model.pth"
SEG_MODEL_PATH = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/model/FracAtlas/Mean_Teacher_350_labeled/unet/iter_19600_dice_0.5554.pth"

SAVE_DIR = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/demo_results"
os.makedirs(SAVE_DIR, exist_ok=True)

# =====================================================
# TRANSFORM – PHẢI GIỐNG TRAIN CLASSIFICATION
# =====================================================
cls_tf = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(1),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


seg_tf = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(1),
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])


print("🔹 Loading classification model...")
cls_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
cls_model.conv1 = nn.Conv2d(
    in_channels=1,
    out_channels=64,
    kernel_size=7,
    stride=2,
    padding=3,
    bias=False
)
cls_model.fc = nn.Linear(cls_model.fc.in_features, 2)

cls_model.load_state_dict(torch.load(CLS_MODEL_PATH, map_location=DEVICE))
cls_model.to(DEVICE)
cls_model.eval()


print("🔹 Loading segmentation model...")
seg_model = net_factory("unet", in_chns=1, class_num=2)
seg_model.load_state_dict(torch.load(SEG_MODEL_PATH, map_location=DEVICE))
seg_model.to(DEVICE)
seg_model.eval()


print("\n🚀 START DEMO PIPELINE\n")

for img_name in os.listdir(DEMO_IMG_DIR):
    img_path = os.path.join(DEMO_IMG_DIR, img_name)
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue

    cls_input = cls_tf(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out = cls_model(cls_input)
        prob = torch.softmax(out, dim=1)[0]
        fracture_prob = prob[0].item()

    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    if fracture_prob < 0.4:
        label = "NON-FRACTURED"
        color = (0, 255, 0)

        cv2.putText(
            vis, f"{label} ({fracture_prob:.3f})",
            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
        )

    elif fracture_prob > 0.6:
        label = "FRACTURED"
        color = (0, 0, 255)

        seg_input = seg_tf(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            seg_out = seg_model(seg_input)
            prob_map = torch.softmax(seg_out, dim=1)[0, 1].cpu().numpy()

        # threshold segmentation
        pred_mask = (prob_map > 0.25).astype(np.uint8)
        pred_mask = cv2.resize(
            pred_mask, img.shape[::-1],
            interpolation=cv2.INTER_NEAREST
        )

        vis[pred_mask == 1] = [0, 0, 255]

        cv2.putText(
            vis, f"{label} ({fracture_prob:.3f})",
            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
        )

    else:
        label = "UNCERTAIN"
        color = (0, 255, 255)

        cv2.putText(
            vis, f"{label} ({fracture_prob:.3f})",
            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
        )

    cv2.imwrite(os.path.join(SAVE_DIR, img_name), vis)

    print(f"{img_name:25s} --> {label.lower()} (fracture_prob={fracture_prob:.3f})")

print("\n✅ DEMO PIPELINE FINISHED")
print(f"📂 Results saved at: {SAVE_DIR}")
