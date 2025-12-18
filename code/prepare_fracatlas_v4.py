import os
import json
import h5py
import numpy as np
import cv2
import glob
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# =====================================================
# PATH CONFIG
# =====================================================
frac_dir = "C:/Users/Admin/Downloads/archive/FracAtlas/images/Fractured"
non_frac_dir = "C:/Users/Admin/Downloads/archive/FracAtlas/images/Non_fractured"
json_file_path = "C:/Users/Admin/Downloads/archive/FracAtlas/Annotations/COCO JSON/COCO_fracture_masks.json"

# OUTPUT SEGMENTATION DATASET
output_dir = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/data/FracAtlas"
target_size = (256, 256)

# =====================================================
def preprocess_segmentation_dataset():
    slices_dir = os.path.join(output_dir, "data", "slices")
    os.makedirs(slices_dir, exist_ok=True)

    print("-> Loading COCO JSON...")
    with open(json_file_path, "r") as f:
        coco = json.load(f)

    name_to_img_id = {img["file_name"]: img["id"] for img in coco["images"]}
    img_id_to_anns = {}
    for ann in coco["annotations"]:
        img_id_to_anns.setdefault(ann["image_id"], []).append(ann["segmentation"])

    processed_files = []

    # =================================================
    # 1️⃣ PROCESS FRACTURED IMAGES (MASK = POLYGON)
    # =================================================
    frac_paths = glob.glob(os.path.join(frac_dir, "*"))
    print(f"-> Found {len(frac_paths)} fractured images")

    for img_path in tqdm(frac_paths, desc="Processing fractured"):
        filename = os.path.basename(img_path)

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        h, w = img.shape
        mask = np.zeros((h, w), dtype=np.uint8)

        if filename in name_to_img_id:
            img_id = name_to_img_id[filename]
            for seg in img_id_to_anns.get(img_id, []):
                poly = np.array(seg).reshape(-1, 2).astype(np.int32)
                cv2.fillPoly(mask, [poly], 1)

        img = cv2.resize(img, target_size)
        mask = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)
        img = img / 255.0

        base = os.path.splitext(filename)[0].replace(" ", "_")
        with h5py.File(os.path.join(slices_dir, base + ".h5"), "w") as f:
            f.create_dataset("image", data=img.astype(np.float32))
            f.create_dataset("label", data=mask.astype(np.uint8))

        processed_files.append(base)

    # =================================================
    # 2️⃣ PROCESS NON-FRACTURED (MASK = ALL ZERO)
    # =================================================
    non_frac_paths = glob.glob(os.path.join(non_frac_dir, "*"))
    print(f"-> Found {len(non_frac_paths)} non-fractured images")

    # 👉 CÂN BẰNG: lấy bằng số ảnh fractured
    non_frac_paths = non_frac_paths[:len(frac_paths)]

    for img_path in tqdm(non_frac_paths, desc="Processing non-fractured"):
        filename = os.path.basename(img_path)

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        img = cv2.resize(img, target_size)
        img = img / 255.0
        mask = np.zeros(target_size, dtype=np.uint8)

        base = "NF_" + os.path.splitext(filename)[0].replace(" ", "_")
        with h5py.File(os.path.join(slices_dir, base + ".h5"), "w") as f:
            f.create_dataset("image", data=img.astype(np.float32))
            f.create_dataset("label", data=mask.astype(np.uint8))

        processed_files.append(base)

    # =================================================
    # 3️⃣ TRAIN / VAL / TEST SPLIT
    # =================================================
    train, val = train_test_split(processed_files, test_size=0.2, random_state=42)

    with open(os.path.join(output_dir, "train_slices.list"), "w") as f:
        f.write("\n".join(train))

    with open(os.path.join(output_dir, "val.list"), "w") as f:
        f.write("\n".join(val))

    with open(os.path.join(output_dir, "test.list"), "w") as f:
        f.write("\n".join(val[:20]))

    print("\n✅ DONE SEGMENTATION DATASET")
    print(f"Total slices: {len(processed_files)}")
    print(f"Saved to: {output_dir}")

# =====================================================
if __name__ == "__main__":
    preprocess_segmentation_dataset()
