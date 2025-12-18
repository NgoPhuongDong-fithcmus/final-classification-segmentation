import os
import torch
import h5py
import numpy as np
import cv2
from networks.net_factory import net_factory

# --- CẤU HÌNH ---
root_path = "C:/Users/Admin/Downloads/archive/FracAtlas/Processed_Full"
model_path = "E:\\hcmus\\KI_1_NAM_4\\UDTGMT\\Project2\\SSL4MIS\\model\\FracAtlas_Run1_136_labeled\\unet\\iter_3000.pth"
# Nếu không có best_model thì đổi thành iter_5000.pth
if not os.path.exists(model_path):
    model_path = "../model/FracAtlas_Run1_136_labeled/unet/iter_5000.pth"

save_dir = "../heatmap_results"

def visualize_heatmap():
    if not os.path.exists(save_dir): os.makedirs(save_dir)
    
    model = net_factory(net_type='unet', in_chns=1, class_num=2)
    model.load_state_dict(torch.load(model_path))
    model.eval().cuda()
    
    # Lấy danh sách test
    test_list_path = root_path + "/test.list"
    with open(test_list_path, "r") as f:
        test_files = [line.strip() for line in f.readlines()]
        
    print(f"-> Dang tao Heatmap cho {len(test_files)} anh...")
    
    for filename in test_files:
        h5_path = os.path.join(root_path, "data/slices", f"{filename}.h5")
        if not os.path.exists(h5_path): continue
        
        h5f = h5py.File(h5_path, 'r')
        img = h5f['image'][:]
        label = h5f['label'][:]
        
        # Dự đoán
        input_tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float().cuda()
        with torch.no_grad():
            output = model(input_tensor)
            # Lấy xác suất của lớp Gãy xương (Class 1)
            # softmax ra 2 kênh: [0: Nền, 1: Gãy]
            prob_map = torch.softmax(output, dim=1)[:, 1, :, :].squeeze(0).cpu().numpy()
            
        # --- Vẽ Heatmap ---
        # Normalize xác suất về 0-255
        prob_show = (prob_map * 255).astype(np.uint8)
        # Tạo bản đồ nhiệt (Màu đỏ là xác suất cao, xanh là thấp)
        heatmap = cv2.applyColorMap(prob_show, cv2.COLORMAP_JET)
        
        # Ảnh gốc
        img_show = (img * 255).astype(np.uint8)
        img_color = cv2.cvtColor(img_show, cv2.COLOR_GRAY2BGR)
        
        # Vẽ viền Xanh Lá (Đáp án thật) lên ảnh gốc
        contours_gt, _ = cv2.findContours((label*255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img_color, contours_gt, -1, (0, 255, 0), 2)
        
        # Trộn ảnh gốc và heatmap
        overlay = cv2.addWeighted(img_color, 0.6, heatmap, 0.4, 0)
        
        # Lưu ảnh
        cv2.imwrite(f"{save_dir}/{filename}_heatmap.png", overlay)
        
    print(f"DONE! Kiem tra folder {save_dir}")

if __name__ == "__main__":
    visualize_heatmap()