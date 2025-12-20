import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from dataloaders.dataset import BaseDataSets
from networks.net_factory import net_factory
from val_2D import test_single_volume

# ================= CONFIG =================
root_path = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/data/FracAtlas"
model_path = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/model/FracAtlas/Run_HighRes_256_350_labeled/unet/iter_17200_dice_0.4067.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= LOAD MODEL =================
model = net_factory("unet", in_chns=1, class_num=2).to(device)
model.load_state_dict(torch.load(model_path))
model.eval()

# ================= VAL DATA =================
val_ds = BaseDataSets(
    base_dir=root_path,
    split="val"
)
val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

# ================= SWEEP =================
thresholds = [0.15, 0.2, 0.25, 0.3, 0.35]

for t in thresholds:
    dice_list = []

    for sample in val_loader:
        metric = test_single_volume(
            sample["image"],
            sample["label"],
            model,
            classes=2,
            threshold=t      # 👈 QUAN TRỌNG
        )
        dice_list.append(metric[0][0])  # dice của class fracture

    print(f"Threshold {t:.2f} → Mean Dice = {np.mean(dice_list):.4f}")
