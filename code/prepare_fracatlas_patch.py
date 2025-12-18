import os
import json
import h5py
import numpy as np
import cv2
import glob
import random
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# =====================================================
# CONFIG – ĐÃ SỬA THEO CẤU TRÚC MỚI
# =====================================================
frac_dir = "C:/Users/Admin/Downloads/archive/FracAtlas/images/Fractured"
json_file_path = "C:/Users/Admin/Downloads/archive/FracAtlas/Annotations/COCO JSON/COCO_fracture_masks.json"

# OUTPUT SẼ LƯU VÀO: data/FracAtlas/segmentation/data/...
BASE_DIR = "data/FracAtlas/segmentation"
output_dir = os.path.join(BASE_DIR, "data")

PATCH_SIZE = 128
NUM_PATCH = 5
# =====================================================

def extract_patch(img, mask, cx, cy, size):
    half = size // 2
    h, w = img.shape

    x1 = max(cx - half, 0)
    y1 = max(cy - half, 0)
    x2 = min(cx + half, w)
    y2 = min(cy + half, h)

    img_patch = img[y1:y2, x1:x2]
    mask_patch = mask[y1:y2, x1:x2]

    if img_patch.shape != (size, size):
        img_patch = cv2.resize(img_patch, (size, size))
        mask_patch = cv2.resize(
            mask_patch, (size, size),
            interpolation=cv2.INTER_NEAREST
        )

    return img_patch, mask_patch

def main():
    slices_dir = os.path.join(output_dir, "slices")
    os.makedirs(slices_dir, exist_ok=True)

    # -------- LOAD COCO --------
    with open(json_file_path) as f:
        coco = json.load(f)

    name_to_id = {img["file_name"]: img["id"] for img in coco["images"]}
    id_to_anns = {}
    for ann in coco["annotations"]:
        id_to_anns.setdefault(ann["image_id"], []).append(ann["segmentation"])

    processed = []

    frac_paths = glob.glob(os.path.join(frac_dir, "*"))
    print(f"Found {len(frac_paths)} fractured images")

    # =================================================
    for img_path in tqdm(frac_paths, desc="Extracting patches"):
        filename = os.path.basename(img_path)

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        h, w = img.shape
        mask = np.zeros((h, w), np.uint8)

        if filename in name_to_id:
            for seg in id_to_anns.get(name_to_id[filename], []):
                poly = np.array(seg).reshape(-1, 2).astype(np.int32)
                cv2.fillPoly(mask, [poly], 1)

        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            continue

        cx_mean = int(xs.mean())
        cy_mean = int(ys.mean())

        for i in range(NUM_PATCH):
            cx = cx_mean + random.randint(-20, 20)
            cy = cy_mean + random.randint(-20, 20)

            img_p, mask_p = extract_patch(
                img, mask, cx, cy, PATCH_SIZE
            )

            img_p = img_p / 255.0

            name = f"{os.path.splitext(filename)[0]}_p{i}"
            h5_path = os.path.join(slices_dir, name + ".h5")

            with h5py.File(h5_path, "w") as f:
                f.create_dataset("image", data=img_p.astype(np.float32))
                f.create_dataset("label", data=mask_p.astype(np.uint8))

            processed.append(name)

    # -------- SPLIT --------
    train, val = train_test_split(
        processed, test_size=0.2, random_state=42
    )

    with open(os.path.join(BASE_DIR, "train_slices.list"), "w") as f:
        f.write("\n".join(train))
    with open(os.path.join(BASE_DIR, "val.list"), "w") as f:
        f.write("\n".join(val))
    with open(os.path.join(BASE_DIR, "test.list"), "w") as f:
        f.write("\n".join(val[:20]))

    print("DONE PATCH-BASED SEGMENTATION DATASET")
    print(f"Total patches: {len(processed)}")
    print(f"Saved at: {BASE_DIR}")

if __name__ == "__main__":
    main()
