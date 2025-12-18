import os

# Đường dẫn folder data giống như trong lệnh train của bạn
# Code đang tìm file tại: ../../data/ACDC/train_slices.list
target_dir = "../../data/ACDC"
target_file = os.path.join(target_dir, "train_slices.list")

# Đảm bảo thư mục tồn tại
if not os.path.exists(target_dir):
    os.makedirs(target_dir)

print(f"Dang tao file danh sach tai: {os.path.abspath(target_file)}")

# Tạo file list chứa tên 20 file dummy data chúng ta đã tạo lúc nãy
# Lưu ý: Code dataset.py thường tự thêm đuôi .h5 nên trong list chỉ cần tên thôi
with open(target_file, "w") as f:
    for i in range(20):
        # Tên khớp với file dummy lúc nãy: patient001_slice000, slice001...
        filename = f"patient001_slice{i:03d}" 
        f.write(filename + "\n")

print("-> DA FIX XONG! Ban co the chay lai lenh train.")