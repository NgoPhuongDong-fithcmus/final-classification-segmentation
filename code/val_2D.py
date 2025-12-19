# import numpy as np
# import torch
# from medpy import metric
# from scipy.ndimage import zoom


# def calculate_metric_percase(pred, gt):
#     pred[pred > 0] = 1
#     gt[gt > 0] = 1
#     if pred.sum() > 0:
#         dice = metric.binary.dc(pred, gt)
#         hd95 = metric.binary.hd95(pred, gt)
#         return dice, hd95
#     else:
#         return 0, 0


# def test_single_volume(image, label, net, classes, patch_size=[256, 256]):
#     image, label = image.squeeze(0).cpu().detach(
#     ).numpy(), label.squeeze(0).cpu().detach().numpy()
#     if len(image.shape) == 2:
#         image = image[np.newaxis, :, :]
#         label = label[np.newaxis, :, :]
#     prediction = np.zeros_like(label)
#     for ind in range(image.shape[0]):
#         slice = image[ind, :, :] # Bây giờ ind=0, slice sẽ lấy đúng tấm ảnh 2D
#         x, y = slice.shape[0], slice.shape[1]
#         slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=0)
#         input = torch.from_numpy(slice).unsqueeze(
#             0).unsqueeze(0).float().cuda()
#         net.eval()
#         with torch.no_grad():
#             out = torch.argmax(torch.softmax(
#                 net(input), dim=1), dim=1).squeeze(0)
#             out = out.cpu().detach().numpy()
#             pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
#             prediction[ind] = pred
#     metric_list = []
#     for i in range(1, classes):
#         metric_list.append(calculate_metric_percase(
#             prediction == i, label == i))
#     return metric_list


# def test_single_volume_ds(image, label, net, classes, patch_size=[256, 256]):
#     image, label = image.squeeze(0).cpu().detach(
#     ).numpy(), label.squeeze(0).cpu().detach().numpy()
#     prediction = np.zeros_like(label)
#     for ind in range(image.shape[0]):
#         slice = image[ind, :, :]
#         x, y = slice.shape[0], slice.shape[1]
#         slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=0)
#         input = torch.from_numpy(slice).unsqueeze(
#             0).unsqueeze(0).float().cuda()
#         net.eval()
#         with torch.no_grad():
#             output_main, _, _, _ = net(input)
#             out = torch.argmax(torch.softmax(
#                 output_main, dim=1), dim=1).squeeze(0)
#             out = out.cpu().detach().numpy()
#             pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
#             prediction[ind] = pred
#     metric_list = []
#     for i in range(1, classes):
#         metric_list.append(calculate_metric_percase(
#             prediction == i, label == i))
#     return metric_list


import numpy as np
import torch
from medpy import metric
from scipy.ndimage import zoom


def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    
    # --- [FIX QUAN TRỌNG] Xử lý trường hợp ảnh không gãy (Mask rỗng) ---
    if gt.sum() == 0:
        # Trường hợp 1: Ảnh gốc KHÔNG gãy
        if pred.sum() == 0:
            return 1.0, 0.0  # Máy đoán đúng là không gãy -> Dice = 1 (Tuyệt đối)
        else:
            return 0.0, 0.0  # Máy đoán sai (tưởng tượng ra gãy) -> Dice = 0
            
    if pred.sum() == 0:
        # Trường hợp 2: Ảnh gốc CÓ gãy, nhưng máy không tìm ra -> Dice = 0
        return 0.0, 0.0
    # -------------------------------------------------------------------

    # Trường hợp 3: Cả 2 đều có vùng gãy -> Tính toán bình thường
    dice = metric.binary.dc(pred, gt)
    try:
        hd95 = metric.binary.hd95(pred, gt)
    except RuntimeError:
        # Phòng hờ trường hợp medpy bị lỗi tính toán hình học
        hd95 = 0.0
        
    return dice, hd95


# def test_single_volume(image, label, net, classes, patch_size=[256, 256]):
#     image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
    
#     # Giữ nguyên fix lỗi 2D -> 3D giả
#     if len(image.shape) == 2:
#         image = image[np.newaxis, :, :]
#         label = label[np.newaxis, :, :]
        
#     prediction = np.zeros_like(label)
#     for ind in range(image.shape[0]):
#         slice = image[ind, :, :]
#         x, y = slice.shape[0], slice.shape[1]
        
#         # Resize ảnh đầu vào (dùng order=3 cho ảnh mượt hơn)
#         if x != patch_size[0] or y != patch_size[1]:
#             slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=3)
            
#         input = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()
#         net.eval()
#         with torch.no_grad():
#             out = torch.argmax(torch.softmax(net(input), dim=1), dim=1).squeeze(0)
#             out = out.cpu().detach().numpy()
            
#             # Resize mask dự đoán về kích thước gốc (dùng order=0 để giữ nhị phân)
#             if x != patch_size[0] or y != patch_size[1]:
#                 pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
#             else:
#                 pred = out
#             prediction[ind] = pred
            
#     metric_list = []
#     for i in range(1, classes):
#         metric_list.append(calculate_metric_percase(prediction == i, label == i))
#     return metric_list
def test_single_volume(image, label, net, classes, patch_size=[256, 256]):
    image, label = image.squeeze(0).cpu().numpy(), label.squeeze(0).cpu().numpy()

    if len(image.shape) == 2:
        image = image[np.newaxis, :, :]
        label = label[np.newaxis, :, :]

    prediction = np.zeros_like(label)

    for ind in range(image.shape[0]):
        slice = image[ind]
        x, y = slice.shape

        if x != patch_size[0] or y != patch_size[1]:
            slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=3)

        input = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()
        net.eval()

        with torch.no_grad():
            output = net(input)
            prob = torch.softmax(output, dim=1)[0, 1].cpu().numpy()

            # 🔥 THRESHOLD
            pred = (prob > 0.3).astype(np.uint8)

        if x != patch_size[0] or y != patch_size[1]:
            pred = zoom(pred, (x / patch_size[0], y / patch_size[1]), order=1)
            pred = (pred > 0.5).astype(np.uint8)

        prediction[ind] = pred

    metric_list = []
    for i in range(1, classes):
        metric_list.append(
            calculate_metric_percase(prediction == i, label == i)
        )

    return metric_list



def test_single_volume_ds(image, label, net, classes, patch_size=[256, 256]):
    # Hàm này ít dùng trong Mean Teacher cơ bản, nhưng cứ fix tương tự cho đồng bộ
    image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
    
    if len(image.shape) == 2:
        image = image[np.newaxis, :, :]
        label = label[np.newaxis, :, :]
        
    prediction = np.zeros_like(label)
    for ind in range(image.shape[0]):
        slice = image[ind, :, :]
        x, y = slice.shape[0], slice.shape[1]
        
        if x != patch_size[0] or y != patch_size[1]:
            slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=3)
            
        input = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()
        net.eval()
        with torch.no_grad():
            output_main, _, _, _ = net(input)
            out = torch.argmax(torch.softmax(output_main, dim=1), dim=1).squeeze(0)
            out = out.cpu().detach().numpy()
            
            if x != patch_size[0] or y != patch_size[1]:
                pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
            else:
                pred = out
            prediction[ind] = pred
            
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(prediction == i, label == i))
    return metric_list