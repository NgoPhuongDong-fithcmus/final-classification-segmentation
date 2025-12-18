import os
import h5py
from tqdm import tqdm

# --- CẤU HÌNH ---
# Đường dẫn đến thư mục dữ liệu (Copy y hệt lệnh train của bạn)
data_root = "C:/Users/Admin/Downloads/archive/FracAtlas/Balanced"
slices_dir = os.path.join(data_root, "data/slices")

# Các file list cần kiểm tra
list_files = ["train_slices.list", "val.list", "test.list"]

def check_h5_file(path):
    """Kiểm tra xem file h5 có chứa key 'image' và 'label' không"""
    try:
        with h5py.File(path, 'r') as f:
            if 'image' not in f.keys() or 'label' not in f.keys():
                return False
            # Kiểm tra thêm xem data có bị rỗng (NaN) không
            img = f['image'][:]
            if img is None: # hoặc kiểm tra shape
                return False
        return True
    except Exception as e:
        # File lỗi không mở được
        return False

print(f"-> Dang kiem tra sau (Deep Clean) tai: {data_root}")

total_removed = 0

for list_name in list_files:
    list_path = os.path.join(data_root, list_name)
    if not os.path.exists(list_path):
        continue
        
    print(f"\nDang quet {list_name}...")
    
    with open(list_path, 'r') as f:
        lines = [line.strip() for line in f.readlines()]
    
    valid_lines = []
    bad_files = []
    
    for line in tqdm(lines):
        h5_path = os.path.join(slices_dir, f"{line}.h5")
        
        # 1. Kiểm tra tồn tại
        if not os.path.exists(h5_path):
            bad_files.append(line)
            continue
            
        # 2. Kiểm tra nội dung bên trong (KeyError fix)
        if check_h5_file(h5_path):
            valid_lines.append(line)
        else:
            bad_files.append(line)

    # Ghi đè lại danh sách sạch
    with open(list_path, 'w') as f:
        f.write("\n".join(valid_lines))
        
    if len(bad_files) > 0:
        print(f"-> Phat hien va loai bo {len(bad_files)} file loi.")
        # print(f"File loi: {bad_files[:5]}...") # In ra 5 file lỗi đầu tiên
        total_removed += len(bad_files)
    else:
        print("-> File list nay sach se.")

print("\n" + "="*30)
print(f"TONG KET: Da loai bo tong cong {total_removed} file loi khoi danh sach.")
print("Ban hay chay lai lenh Train ngay bay gio!")
print("="*30)