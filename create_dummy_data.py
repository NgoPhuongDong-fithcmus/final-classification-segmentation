import os
import h5py
import numpy as np

# 1. Cấu hình đường dẫn (Tạo thư mục data ngang hàng với code)
# Cấu trúc sẽ là: ../data/ACDC/data/slices/
root_dir = "../data/ACDC/data/slices"
list_dir = "./code/lists/lists_ACDC"  # Thư mục chứa danh sách file train trong repo

if not os.path.exists(root_dir):
    os.makedirs(root_dir)
if not os.path.exists(list_dir):
    os.makedirs(list_dir)

print(f"Dang tao du lieu gia tai: {root_dir}")

# 2. Tạo 20 file .h5 giả (Mỗi file là 1 ảnh 256x256)
train_files = []
for i in range(20):
    filename = f"patient001_slice{i:03d}"
    file_path = os.path.join(root_dir, f"{filename}.h5")
    
    # Tạo ảnh ngẫu nhiên và mask ngẫu nhiên
    img = np.random.rand(256, 256).astype(np.float32)
    label = np.random.randint(0, 4, size=(256, 256)).astype(np.uint8) # 4 class nhu ACDC
    
    with h5py.File(file_path, 'w') as f:
        f.create_dataset('image', data=img)
        f.create_dataset('label', data=label)
    
    train_files.append(filename)

print("-> Da tao xong 20 file .h5")

# 3. Tạo file train.txt (Danh sách các file dùng để train)
# Repo SSL4MIS cần file này để biết cần đọc ảnh nào
with open(os.path.join(list_dir, "train.txt"), "w") as f:
    for filename in train_files:
        f.write(filename + "\n")

print(f"-> Da tao xong file list train tai: {os.path.join(list_dir, 'train.txt')}")
print("SAN SANG DE CHAY!")