import os

# Đường dẫn folder data
target_dir = "../../data/ACDC"
target_file = os.path.join(target_dir, "val.list")

print(f"Dang tao file validation list tai: {os.path.abspath(target_file)}")

# Chúng ta lấy tạm 4 file đầu tiên trong bộ dữ liệu giả để làm tập validation
with open(target_file, "w") as f:
    for i in range(4):
        # Tên file khớp với dữ liệu giả đã tạo
        filename = f"patient001_slice{i:03d}" 
        f.write(filename + "\n")

print("-> DA FIX XONG VAL LIST!")