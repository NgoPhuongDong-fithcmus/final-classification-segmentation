# import os, cv2, glob
# from sklearn.model_selection import train_test_split
# from tqdm import tqdm

# frac_dir = "C:/Users/Admin/Downloads/archive/FracAtlas/images/Fractured"
# non_frac_dir = "C:/Users/Admin/Downloads/archive/FracAtlas/images/Non_fractured"
# out_dir = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/data/FracAtlas/classification"
# img_size = (224,224)

# def save(paths, label, split):
#     d = os.path.join(out_dir, split, label)
#     os.makedirs(d, exist_ok=True)
#     for p in tqdm(paths):
#         img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
#         if img is None: continue
#         img = cv2.resize(img, img_size)
#         cv2.imwrite(os.path.join(d, os.path.basename(p)), img)

# def main():
#     frac = glob.glob(os.path.join(frac_dir,"*"))
#     nonf = glob.glob(os.path.join(non_frac_dir,"*"))

#     f_tr,f_tmp = train_test_split(frac, test_size=0.3, random_state=42)
#     f_va,f_te  = train_test_split(f_tmp, test_size=0.5, random_state=42)
#     n_tr,n_tmp = train_test_split(nonf, test_size=0.3, random_state=42)
#     n_va,n_te  = train_test_split(n_tmp, test_size=0.5, random_state=42)

#     save(f_tr,"fractured","train")
#     save(f_va,"fractured","val")
#     save(f_te,"fractured","test")
#     save(n_tr,"non_fractured","train")
#     save(n_va,"non_fractured","val")
#     save(n_te,"non_fractured","test")

# if __name__=="__main__":
#     main()


import os, cv2, glob, shutil
import random 
from sklearn.model_selection import train_test_split
from tqdm import tqdm

frac_dir = "C:/Users/Admin/Downloads/archive/FracAtlas/images/Fractured"
non_frac_dir = "C:/Users/Admin/Downloads/archive/FracAtlas/images/Non_fractured"
out_dir = "E:/hcmus/KI_1_NAM_4/UDTGMT/Project2/SSL4MIS/data/FracAtlas/classification"
img_size = (224,224)

def save(paths, label, split):
    d = os.path.join(out_dir, split, label)
    os.makedirs(d, exist_ok=True)
    for p in tqdm(paths):
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None: 
            continue
        cv2.imwrite(os.path.join(d, os.path.basename(p)), img)

def main():
    # 🔥 XOÁ DATA CŨ
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    frac = glob.glob(os.path.join(frac_dir,"*"))
    nonf = glob.glob(os.path.join(non_frac_dir,"*"))

    random.shuffle(frac)
    random.shuffle(nonf)

    # 🔥 CÂN BẰNG 1:1
    min_len = min(len(frac), len(nonf))
    frac = frac[:min_len]
    nonf = nonf[:min_len]

    print(f"Balanced dataset: {len(frac)} fractured | {len(nonf)} non-fractured")

    # split
    f_tr,f_tmp = train_test_split(frac, test_size=0.3, random_state=42)
    f_va,f_te  = train_test_split(f_tmp, test_size=0.5, random_state=42)
    n_tr,n_tmp = train_test_split(nonf, test_size=0.3, random_state=42)
    n_va,n_te  = train_test_split(n_tmp, test_size=0.5, random_state=42)

    save(f_tr,"fractured","train")
    save(f_va,"fractured","val")
    save(f_te,"fractured","test")

    save(n_tr,"non_fractured","train")
    save(n_va,"non_fractured","val")
    save(n_te,"non_fractured","test")

    print("✅ DONE PREPARE CLASSIFICATION DATA")

if __name__=="__main__":
    main()
