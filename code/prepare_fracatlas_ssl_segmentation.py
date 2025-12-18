import os
import json
import h5py
import numpy as np
import cv2
import glob
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# ================= CONFIG =================
frac_dir = "C:/Users/Admin/Downloads/archive/FracAtlas/images/Fractured"
non_frac_dir = "C:/Users/Admin/Downloads/archive/FracAtlas/images/Non_fractured"
json_file = "C:/Users/Admin/Downloads/archive/FracAtlas/Annotations/COCO JSON/COCO_fracture_masks.json"

output_dir = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/data/FracAtlas"
slices_dir = os.path.join(output_dir, "data/slices")
target_size = (256, 256)

os.makedirs(slices_dir, exist_ok=True)

# ================= LOAD COCO =================
with open(json_file, "r") as f:
    coco = json.load(f)

name2id = {img["file_name"]: img["id"] for img in coco["images"]}
id2anns = {}
for ann in coco["annotations"]:
    id2anns.setdefault(ann["image_id"], []).append(ann["segmentation"])

labeled_files = []
unlabeled_files = []

# ================= FRACTURED (LABELED) =================
frac_paths = glob.glob(os.path.join(frac_dir, "*"))
print(f"Fractured images: {len(frac_paths)}")

for p in tqdm(frac_paths, desc="Processing fractured"):
    name = os.path.basename(p)
    img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue

    h, w = img.shape
    mask = np.zeros((h, w), dtype=np.uint8)

    if name in name2id:
        for seg in id2anns.get(name2id[name], []):
            poly = np.array(seg).reshape(-1, 2).astype(np.int32)
            cv2.fillPoly(mask, [poly], 1)

    img = cv2.resize(img, target_size) / 255.0
    mask = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)

    base = "F_" + os.path.splitext(name)[0]
    with h5py.File(os.path.join(slices_dir, base + ".h5"), "w") as f:
        f.create_dataset("image", data=img.astype(np.float32))
        f.create_dataset("label", data=mask.astype(np.uint8))

    labeled_files.append(base)

# ================= NON-FRACTURED (UNLABELED) =================
non_frac_paths = glob.glob(os.path.join(non_frac_dir, "*"))
print(f"Non-fractured images: {len(non_frac_paths)}")

for p in tqdm(non_frac_paths, desc="Processing non-fractured"):
    name = os.path.basename(p)
    img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue

    img = cv2.resize(img, target_size) / 255.0
    base = "NF_" + os.path.splitext(name)[0]

    with h5py.File(os.path.join(slices_dir, base + ".h5"), "w") as f:
        f.create_dataset("image", data=img.astype(np.float32))

    unlabeled_files.append(base)

# ================= SPLIT =================
train_l, val_l = train_test_split(labeled_files, test_size=0.2, random_state=42)

with open(os.path.join(output_dir, "train_slices.list"), "w") as f:
    f.write("\n".join(train_l))

with open(os.path.join(output_dir, "val.list"), "w") as f:
    f.write("\n".join(val_l))

with open(os.path.join(output_dir, "test.list"), "w") as f:
    f.write("\n".join(val_l[:20]))

with open(os.path.join(output_dir, "unlabeled.list"), "w") as f:
    f.write("\n".join(unlabeled_files))

print("✅ Semi-supervised dataset ready")
