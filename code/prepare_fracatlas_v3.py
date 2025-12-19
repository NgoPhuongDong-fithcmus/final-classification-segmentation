# import os
# import json
# import h5py
# import numpy as np
# import cv2
# import glob
# from tqdm import tqdm
# from sklearn.model_selection import train_test_split

# # --- CẤU HÌNH ĐƯỜNG DẪN (QUAN TRỌNG) ---
# # 1. Đường dẫn folder ảnh
# frac_dir = "C:/Users/Admin/Downloads/archive/FracAtlas/images/Fractured"
# non_frac_dir = "C:/Users/Admin/Downloads/archive/FracAtlas/images/Non_fractured"

# # 2. Đường dẫn file JSON
# json_file_path = "C:/Users/Admin/Downloads/archive/FracAtlas/Annotations/COCO JSON/COCO_fracture_masks.json"

# # 3. Nơi lưu output
# output_dir = "C:/Users/Admin/Downloads/archive/FracAtlas/Processed_Full"
# target_size = (256, 256) 

# def preprocess_full_dataset():
#     # --- BƯỚC 1: CHUẨN BỊ ---
#     slices_dir = os.path.join(output_dir, "data/slices")
#     if not os.path.exists(slices_dir):
#         os.makedirs(slices_dir)

#     # Load JSON Annotation
#     print("-> Dang doc file JSON...")
#     if os.path.exists(json_file_path):
#         with open(json_file_path, 'r') as f:
#             coco_data = json.load(f)
#         # Map tên file -> annotations
#         name_to_img_id = {img['file_name']: img['id'] for img in coco_data['images']}
#         img_id_to_anns = {}
#         for ann in coco_data['annotations']:
#             img_id = ann['image_id']
#             if img_id not in img_id_to_anns: img_id_to_anns[img_id] = []
#             img_id_to_anns[img_id].append(ann['segmentation'])
#     else:
#         print("CANH BAO: Khong tim thay JSON! Chi xu ly anh Non-fractured hoac bo qua annotation.")
#         name_to_img_id = {}
#         img_id_to_anns = {}

#     processed_files = []

#     # --- BƯỚC 2: XỬ LÝ ẢNH FRACTURED (CÓ GÃY) ---
#     frac_paths = glob.glob(os.path.join(frac_dir, "*"))
#     print(f"-> Tim thay {len(frac_paths)} anh Fractured.")
    
#     for img_path in tqdm(frac_paths, desc="Xu ly Fractured"):
#         filename = os.path.basename(img_path)
        
#         # Đọc ảnh
#         img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#         if img is None: continue
#         h, w = img.shape
        
#         # Tạo Mask từ JSON
#         mask = np.zeros((h, w), dtype=np.uint8)
#         if filename in name_to_img_id:
#             img_id = name_to_img_id[filename]
#             if img_id in img_id_to_anns:
#                 for seg in img_id_to_anns[img_id]:
#                     poly = np.array(seg).reshape((-1, 2)).astype(np.int32)
#                     cv2.fillPoly(mask, [poly], 1)
        
#         # Resize & Save
#         save_h5(img, mask, filename, slices_dir, processed_files)

#     # --- BƯỚC 3: XỬ LÝ ẢNH NON-FRACTURED (KHÔNG GÃY) ---
#     non_frac_paths = glob.glob(os.path.join(non_frac_dir, "*"))
#     print(f"-> Tim thay {len(non_frac_paths)} anh Non-Fractured.")
    
#     # Lấy mẫu khoảng 500-1000 ảnh Non-fractured thôi (nếu nhiều quá sẽ bị lệch dữ liệu)
#     # Hoặc lấy hết nếu bạn muốn dùng làm dữ liệu Unlabeled
#     # Ở đây mình lấy hết:
#     for img_path in tqdm(non_frac_paths, desc="Xu ly Non-Fractured"):
#         filename = os.path.basename(img_path)
        
#         # Đọc ảnh
#         img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#         if img is None: continue
#         h, w = img.shape
        
#         # Tạo Mask ĐEN (Toàn số 0)
#         mask = np.zeros((h, w), dtype=np.uint8)
        
#         # Resize & Save
#         save_h5(img, mask, filename, slices_dir, processed_files)

#     # --- BƯỚC 4: TẠO LIST TRAIN/VAL/TEST ---
#     print(f"-> Tong cong da xu ly: {len(processed_files)} files .h5")
#     train_files, val_files = train_test_split(processed_files, test_size=0.2, random_state=42)
    
#     with open(os.path.join(output_dir, "train_slices.list"), "w") as f:
#         f.write("\n".join(train_files))
#     with open(os.path.join(output_dir, "val.list"), "w") as f:
#         f.write("\n".join(val_files))
#     with open(os.path.join(output_dir, "test.list"), "w") as f:
#         f.write("\n".join(val_files[:20])) 

#     print("DONE! Du lieu da san sang (Bao gom ca GAY va KHONG GAY).")

# def save_h5(img, mask, filename, slices_dir, processed_files):
#     # Resize
#     img = cv2.resize(img, target_size)
#     mask = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)
    
#     # Normalize
#     img = img / 255.0
    
#     # Save
#     base_name = os.path.splitext(filename)[0].replace(" ", "_")
#     h5_path = os.path.join(slices_dir, f"{base_name}.h5")
    
#     with h5py.File(h5_path, 'w') as f:
#         f.create_dataset('image', data=img.astype(np.float32))
#         f.create_dataset('label', data=mask.astype(np.uint8))
        
#     processed_files.append(base_name)

# if __name__ == "__main__":
#     preprocess_full_dataset()



# import os
# import json
# import h5py
# import numpy as np
# import cv2
# import glob
# import random 
# from tqdm import tqdm
# from sklearn.model_selection import train_test_split

# # --- CẤU HÌNH ĐƯỜNG DẪN ---
# frac_dir = "C:/Users/Admin/Downloads/archive/FracAtlas/images/Fractured"
# non_frac_dir = "C:/Users/Admin/Downloads/archive/FracAtlas/images/Non_fractured"
# json_file_path = "C:/Users/Admin/Downloads/archive/FracAtlas/Annotations/COCO JSON/COCO_fracture_masks.json"

# # [THAY ĐỔI] Lưu vào folder mới để phân biệt
# output_dir = "C:/Users/Admin/Downloads/archive/FracAtlas/Balanced"
# target_size = (256, 256)

# def preprocess_balanced_dataset():
#     # --- BƯỚC 1: CHUẨN BỊ ---
#     slices_dir = os.path.join(output_dir, "data/slices")
#     if not os.path.exists(slices_dir):
#         os.makedirs(slices_dir)

#     print("-> Dang doc file JSON...")
#     if os.path.exists(json_file_path):
#         with open(json_file_path, 'r') as f:
#             coco_data = json.load(f)
#         name_to_img_id = {img['file_name']: img['id'] for img in coco_data['images']}
#         img_id_to_anns = {}
#         for ann in coco_data['annotations']:
#             img_id = ann['image_id']
#             if img_id not in img_id_to_anns: img_id_to_anns[img_id] = []
#             img_id_to_anns[img_id].append(ann['segmentation'])
#     else:
#         print("CANH BAO: Khong tim thay JSON!")
#         name_to_img_id = {}
#         img_id_to_anns = {}

#     processed_files = []

#     # --- BƯỚC 2: XỬ LÝ ẢNH FRACTURED (GIỮ NGUYÊN TOÀN BỘ) ---
#     frac_paths = glob.glob(os.path.join(frac_dir, "*"))
#     print(f"-> Tim thay {len(frac_paths)} anh Fractured.")
    
#     for img_path in tqdm(frac_paths, desc="Xu ly Fractured"):
#         filename = os.path.basename(img_path)
#         img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#         if img is None: continue
#         h, w = img.shape
        
#         mask = np.zeros((h, w), dtype=np.uint8)
#         if filename in name_to_img_id:
#             img_id = name_to_img_id[filename]
#             if img_id in img_id_to_anns:
#                 for seg in img_id_to_anns[img_id]:
#                     poly = np.array(seg).reshape((-1, 2)).astype(np.int32)
#                     cv2.fillPoly(mask, [poly], 1)
        
#         save_h5(img, mask, filename, slices_dir, processed_files)

#     # --- [QUAN TRỌNG] ĐẾM SỐ LƯỢNG ẢNH GÃY ĐỂ CÂN BẰNG ---
#     num_fractured = len(processed_files)
#     print(f"\n-> Da xu ly xong {num_fractured} anh Gay xuong.")

#     # --- BƯỚC 3: XỬ LÝ ẢNH NON-FRACTURED (CÂN BẰNG 1:1) ---
#     non_frac_paths = glob.glob(os.path.join(non_frac_dir, "*"))
#     print(f"-> Tim thay {len(non_frac_paths)} anh Non-Fractured trong kho.")
    
#     # Logic cân bằng dữ liệu
#     if len(non_frac_paths) > num_fractured:
#         print(f"-> [BALANCING] Dang lay mau ngau nhien {num_fractured} anh Non-Fractured (Ty le 1:1)...")
#         random.seed(42) # Cố định seed để kết quả giống nhau mỗi lần chạy
#         random.shuffle(non_frac_paths)
#         # Chỉ lấy số lượng bằng với số ảnh gãy
#         non_frac_paths = non_frac_paths[:num_fractured]
#     else:
#         print("-> So luong Non-Fractured it hon Fractured, lay toan bo.")

#     for img_path in tqdm(non_frac_paths, desc="Xu ly Non-Fractured"):
#         filename = os.path.basename(img_path)
#         img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#         if img is None: continue
#         h, w = img.shape
#         mask = np.zeros((h, w), dtype=np.uint8) # Mask đen
#         save_h5(img, mask, filename, slices_dir, processed_files)

#     # --- BƯỚC 4: TẠO LIST ---
#     print(f"\n-> TONG CONG DATASET: {len(processed_files)} files .h5")
#     train_files, val_files = train_test_split(processed_files, test_size=0.2, random_state=42)
    
#     with open(os.path.join(output_dir, "train_slices.list"), "w") as f:
#         f.write("\n".join(train_files))
#     with open(os.path.join(output_dir, "val.list"), "w") as f:
#         f.write("\n".join(val_files))
#     # Lấy 20 ảnh val làm test
#     with open(os.path.join(output_dir, "test.list"), "w") as f:
#         f.write("\n".join(val_files[:20])) 

#     print(f"DONE! Du lieu da duoc luu tai: {output_dir}")

# def save_h5(img, mask, filename, slices_dir, processed_files):
#     img = cv2.resize(img, target_size)
#     mask = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)
#     img = img / 255.0
    
#     base_name = os.path.splitext(filename)[0].replace(" ", "_")
#     h5_path = os.path.join(slices_dir, f"{base_name}.h5")
    
#     with h5py.File(h5_path, 'w') as f:
#         f.create_dataset('image', data=img.astype(np.float32))
#         f.create_dataset('label', data=mask.astype(np.uint8))
        
#     processed_files.append(base_name)

# if __name__ == "__main__":
#     preprocess_balanced_dataset()


import os
import json
import h5py
import numpy as np
import cv2
import glob
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# =====================================================
# PATH CONFIG (CHỈ SEGMENTATION – ẢNH GÃY)
# =====================================================
frac_dir = "C:/Users/Admin/Downloads/archive/FracAtlas/images/Fractured"
json_file_path = "C:/Users/Admin/Downloads/archive/FracAtlas/Annotations/COCO JSON/COCO_fracture_masks.json"

# Output đúng với folder bạn đang có: data/FracAtlas/...
output_dir = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/data/FracAtlas"
target_size = (384, 384)

def apply_clahe(img):
    """Tăng tương phản cho ảnh X-quang"""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)

# =====================================================
def preprocess_segmentation_dataset():
    # ----- tạo folder slices -----
    slices_dir = os.path.join(output_dir, "data/slices")
    os.makedirs(slices_dir, exist_ok=True)

    # ----- load COCO JSON -----
    print("-> Loading COCO JSON annotations...")
    with open(json_file_path, "r") as f:
        coco = json.load(f)

    name_to_img_id = {img["file_name"]: img["id"] for img in coco["images"]}
    img_id_to_anns = {}
    for ann in coco["annotations"]:
        img_id_to_anns.setdefault(ann["image_id"], []).append(ann["segmentation"])

    processed_files = []

    # =================================================
    # CHỈ XỬ LÝ ẢNH FRACTURED
    # =================================================
    frac_paths = glob.glob(os.path.join(frac_dir, "*"))
    print(f"-> Found {len(frac_paths)} fractured images")

    for img_path in tqdm(frac_paths, desc="Processing fractured images"):
        filename = os.path.basename(img_path)

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        h, w = img.shape
        mask = np.zeros((h, w), dtype=np.uint8)

        # tạo mask từ COCO polygon
        if filename in name_to_img_id:
            img_id = name_to_img_id[filename]
            for seg in img_id_to_anns.get(img_id, []):
                poly = np.array(seg).reshape(-1, 2).astype(np.int32)
                cv2.fillPoly(mask, [poly], 1)
        
        img = apply_clahe(img)
        # resize + normalize
        img = cv2.resize(img, target_size)
        mask = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)
        img = img / 255.0

        base_name = os.path.splitext(filename)[0].replace(" ", "_")
        h5_path = os.path.join(slices_dir, base_name + ".h5")

        with h5py.File(h5_path, "w") as f:
            f.create_dataset("image", data=img.astype(np.float32))
            f.create_dataset("label", data=mask.astype(np.uint8))

        processed_files.append(base_name)

    # =================================================
    # TẠO TRAIN / VAL / TEST LIST
    # =================================================
    train_files, val_files = train_test_split(
        processed_files, test_size=0.2, random_state=42
    )

    with open(os.path.join(output_dir, "train_slices.list"), "w") as f:
        f.write("\n".join(train_files))

    with open(os.path.join(output_dir, "val.list"), "w") as f:
        f.write("\n".join(val_files))

    with open(os.path.join(output_dir, "test.list"), "w") as f:
        f.write("\n".join(val_files[:20]))

    print("DONE! Segmentation dataset is ready.")
    print(f"-> Total fractured slices: {len(processed_files)}")
    print(f"-> Saved to: {output_dir}")

# =====================================================
if __name__ == "__main__":
    preprocess_segmentation_dataset()
