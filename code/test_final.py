# import argparse
# import os
# import torch
# import h5py
# import numpy as np
# import cv2
# from tqdm import tqdm
# from networks.net_factory import net_factory

# # --- CẤU HÌNH (SỬA LẠI NẾU CẦN) ---
# root_path = "C:/Users/Admin/Downloads/archive/FracAtlas/Balanced"
# # Đường dẫn model tốt nhất (Kiểm tra lại tên folder xem đúng chưa)
# model_path = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/model/FracAtlas/Mean_Teacher_350_labeled/unet/iter_19200_dice_0.5202.pth"
# # Nơi lưu ảnh kết quả
# save_dir = "../test_results" 

# def calculate_dice(pred, target):
#     smooth = 1e-5
#     intersect = np.sum(pred * target)
#     y_sum = np.sum(pred * pred)
#     z_sum = np.sum(target * target)
#     return (2 * intersect + smooth) / (z_sum + y_sum + smooth)

# def remove_small_objects(pred_mask, min_size=100):
#     """
#     Hàm lọc nhiễu: Loại bỏ các vùng trắng quá nhỏ (nhỏ hơn min_size pixels)
#     Giúp tăng điểm Dice và giảm báo động giả.
#     """
#     output = np.zeros_like(pred_mask)
#     # Tìm các vùng liên thông
#     num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(pred_mask.astype(np.uint8), connectivity=8)
    
#     for i in range(1, num_labels): # Bỏ qua nhãn 0 (nền)
#         area = stats[i, cv2.CC_STAT_AREA]
#         if area >= min_size:
#             output[labels == i] = 1
#     return output

# def test_final():
#     if not os.path.exists(save_dir): os.makedirs(save_dir)
    
#     # 1. Load Model
#     print(f"-> Dang load model: {model_path}")
#     model = net_factory(net_type='unet', in_chns=1, class_num=2)
    
#     if os.path.exists(model_path):
#         model.load_state_dict(torch.load(model_path))
#     # else:
#     #     # Fallback: Nếu không có best_model thì dùng iter_9000
#     #     fallback = model_path.replace("unet_best_model.pth", "iter_9000.pth")
#     #     if os.path.exists(fallback):
#     #         print("-> Khong tim thay best model, dung tam iter_9000.")
#     #         model.load_state_dict(torch.load(fallback))
#     #     else:
#     #         print("LOI: Khong tim thay file model nao!")
#     #         return

#     model.eval().cuda()
    
#     # 2. Đọc danh sách Test
#     test_list_file = os.path.join(root_path, "test.list")
#     if not os.path.exists(test_list_file):
#         print("LOI: Khong tim thay file test.list")
#         return

#     with open(test_list_file, "r") as f:
#         test_files = [line.strip() for line in f.readlines()]
        
#     print(f"-> Bat dau test tren {len(test_files)} anh...")
    
#     dice_scores = []
    
#     # 3. Vòng lặp Test
#     for filename in tqdm(test_files):
#         h5_path = os.path.join(root_path, "data/slices", f"{filename}.h5")
#         if not os.path.exists(h5_path): continue
        
#         h5f = h5py.File(h5_path, 'r')
#         img = h5f['image'][:]
#         label = h5f['label'][:] # Label gốc (0 và 1)
        
#         # Dự đoán
#         input_tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float().cuda()
#         with torch.no_grad():
#             output = model(input_tensor)
#             # Lấy lớp có xác suất cao nhất (Argmax)
#             pred = torch.argmax(torch.softmax(output, dim=1), dim=1).squeeze(0).cpu().numpy()
            
#         # Tính Dice (Chỉ tính cho lớp 1 - Gãy xương)
#         dice = calculate_dice(pred == 1, label == 1)
#         dice_scores.append(dice)
        
#         # --- VẼ ẢNH KẾT QUẢ ---
#         # Chỉ vẽ những ảnh CÓ gãy xương (hoặc máy đoán là gãy) để đỡ tốn dung lượng
#         if np.sum(label) > 0 or np.sum(pred) > 0:
#             img_show = (img * 255).astype(np.uint8)
#             img_color = cv2.cvtColor(img_show, cv2.COLOR_GRAY2BGR)
            
#             # Label thật (Màu Xanh Lá)
#             contours_gt, _ = cv2.findContours((label*255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#             cv2.drawContours(img_color, contours_gt, -1, (0, 255, 0), 2)
            
#             # Máy đoán (Màu Đỏ)
#             contours_pred, _ = cv2.findContours((pred*255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#             cv2.drawContours(img_color, contours_pred, -1, (0, 0, 255), 2)
            
#             # Ghi điểm Dice lên ảnh
#             cv2.putText(img_color, f"Dice: {dice:.4f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
#             cv2.imwrite(f"{save_dir}/{filename}_dice_{dice:.2f}.png", img_color)

#     # 4. Kết quả chung cuộc
#     mean_dice = np.mean(dice_scores)
#     print("\n" + "="*30)
#     print(f"KET QUA CUOI CUNG (Tren {len(dice_scores)} anh):")
#     print(f"-> Mean Dice Score: {mean_dice:.4f}")
#     print(f"-> Anh ket qua luu tai: {save_dir}")
#     print("="*30)

# if __name__ == "__main__":
#     test_final()

# import argparse
# import os
# import torch
# import h5py
# import numpy as np
# import cv2
# from tqdm import tqdm
# from networks.net_factory import net_factory

# # --- CẤU HÌNH ---
# root_path = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/data/FracAtlas"
# # Model xịn nhất của bạn hiện tại (Dice ~0.52)
# model_path = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/model/FracAtlas/Mean_Teacher_350_labeled/unet/iter_19600_dice_0.5554.pth"
# save_dir = "../test_results_new_1" # Đổi tên folder để không lẫn với cái cũ

# def calculate_dice(pred, target):
#     smooth = 1e-5
#     intersect = np.sum(pred * target)
#     y_sum = np.sum(pred * pred)
#     z_sum = np.sum(target * target)
#     return (2 * intersect + smooth) / (z_sum + y_sum + smooth)

# def remove_small_objects(pred_mask, min_size=20):
#     """
#     Hàm lọc nhiễu: Loại bỏ các vùng trắng quá nhỏ
#     """
#     output = np.zeros_like(pred_mask)
#     num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(pred_mask.astype(np.uint8), connectivity=8)
    
#     for i in range(1, num_labels): # Bỏ qua nhãn 0
#         area = stats[i, cv2.CC_STAT_AREA]
#         if area >= min_size:
#             output[labels == i] = 1
#     return output

# def test_final():
#     if not os.path.exists(save_dir): os.makedirs(save_dir)
    
#     # 1. Load Model
#     print(f"-> Dang load model: {model_path}")
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     model = net_factory(net_type='unet', in_chns=1, class_num=2)

#     if os.path.exists(model_path):
#         model.load_state_dict(torch.load(model_path, map_location=device))
#     else:
#         print(f"LOI: Khong tim thay file model tai {model_path}")
#         return

#     model.to(device)
#     model.eval()
    
#     # 2. Đọc danh sách Test
#     test_list_file = os.path.join(root_path, "test.list")
#     if not os.path.exists(test_list_file):
#         print("LOI: Khong tim thay file test.list")
#         return

#     with open(test_list_file, "r") as f:
#         test_files = [line.strip() for line in f.readlines()]
        
#     print(f"-> Bat dau test tren {len(test_files)} anh...")
    
#     dice_scores = []
    
#     # 3. Vòng lặp Test
#     for filename in tqdm(test_files):
#         h5_path = os.path.join(root_path, "data/slices", f"{filename}.h5")
#         if not os.path.exists(h5_path): continue
        
#         h5f = h5py.File(h5_path, 'r')
#         img = h5f['image'][:]
#         label = h5f['label'][:]
        
#         # Dự đoán
#         input_tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float().cuda()
#         with torch.no_grad():
#             output = model(input_tensor)
#             pred_raw = torch.argmax(torch.softmax(output, dim=1), dim=1).squeeze(0).cpu().numpy()
            
#         # --- [QUAN TRỌNG] GỌI HÀM LỌC NHIỄU Ở ĐÂY ---
#         # Tôi để min_size=50 (trung tính), bạn có thể thử 100 nếu muốn lọc mạnh hơn
#         pred = remove_small_objects(pred_raw, min_size=20)

#         # Tính Dice
#         dice = calculate_dice(pred == 1, label == 1)
#         dice_scores.append(dice)
        
#         # --- VẼ ẢNH KẾT QUẢ ---
#         if np.sum(label) > 0 or np.sum(pred) > 0:
#             img_show = (img * 255).astype(np.uint8)
#             img_color = cv2.cvtColor(img_show, cv2.COLOR_GRAY2BGR)
            
#             # Label thật (Xanh Lá)
#             contours_gt, _ = cv2.findContours((label*255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#             cv2.drawContours(img_color, contours_gt, -1, (0, 255, 0), 2)
            
#             # Máy đoán (Đỏ) - ĐÃ LỌC NHIỄU
#             contours_pred, _ = cv2.findContours((pred*255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#             cv2.drawContours(img_color, contours_pred, -1, (0, 0, 255), 2)
            
#             cv2.putText(img_color, f"Dice: {dice:.4f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
#             cv2.imwrite(f"{save_dir}/{filename}_dice_{dice:.2f}.png", img_color)

#     # 4. Kết quả chung cuộc
#     mean_dice = np.mean(dice_scores)
#     print("\n" + "="*30)
#     print(f"KET QUA CUOI CUNG (Tren {len(dice_scores)} anh):")
#     print(f"-> Mean Dice Score: {mean_dice:.4f}")
#     print(f"-> Anh ket qua luu tai: {save_dir}")
#     print("="*30)

# if __name__ == "__main__":
#     test_final()


import os
import torch
import h5py
import numpy as np
import cv2
from tqdm import tqdm
from networks.net_factory import net_factory

# ================= CONFIG =================
root_path = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/data/FracAtlas"
model_path = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/model/FracAtlas/Mean_Teacher_350_labeled/unet/iter_19600_dice_0.5554.pth"
save_dir = "../test_results_patch_best"
patch_size = 256
stride = 128
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= METRIC =================
def dice_score(pred, gt):
    smooth = 1e-5
    inter = np.sum(pred * gt)
    return (2*inter + smooth) / (np.sum(pred) + np.sum(gt) + smooth)

# ================= PATCH INFERENCE =================
def infer_patchwise(model, img):
    H, W = img.shape
    prob_map = np.zeros((H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)

    for y in range(0, H-patch_size+1, stride):
        for x in range(0, W-patch_size+1, stride):
            patch = img[y:y+patch_size, x:x+patch_size]
            tensor = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).float().to(device)

            with torch.no_grad():
                out = model(tensor)
                prob = torch.softmax(out, dim=1)[0,1].cpu().numpy()

            prob_map[y:y+patch_size, x:x+patch_size] += prob
            count_map[y:y+patch_size, x:x+patch_size] += 1

    prob_map /= np.maximum(count_map, 1)
    return (prob_map > 0.4).astype(np.uint8)

# ================= MAIN =================
def main():
    os.makedirs(save_dir, exist_ok=True)

    model = net_factory("unet", in_chns=1, class_num=2).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    with open(os.path.join(root_path, "test.list")) as f:
        test_files = [l.strip() for l in f]

    dices = []

    for name in tqdm(test_files):
        with h5py.File(os.path.join(root_path, "data/slices", name+".h5")) as f:
            img = f["image"][:]
            gt  = f["label"][:]

        pred = infer_patchwise(model, img)
        d = dice_score(pred, gt)
        dices.append(d)

        # visualize
        vis = cv2.cvtColor((img*255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

        # ===== Ground Truth contour (GREEN) =====
        gt_mask = (gt * 255).astype(np.uint8)
        cnts_gt, _ = cv2.findContours(gt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts_gt, -1, (0, 255, 0), 2)

        # ===== Prediction contour (RED) – vẽ ĐÈ LÊN =====
        pred_mask = (pred * 255).astype(np.uint8)
        cnts_pred, _ = cv2.findContours(pred_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts_pred, -1, (0, 0, 255), 2)

        # ===== Dice text =====
        cv2.putText(
            vis,
            f"Dice: {d:.3f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        cv2.imwrite(f"{save_dir}/{name}_dice_{d:.2f}.png", vis)


    print("\n==============================")
    print(f"MEAN DICE (PATCH INFERENCE): {np.mean(dices):.4f}")
    print("==============================")

if __name__ == "__main__":
    main()