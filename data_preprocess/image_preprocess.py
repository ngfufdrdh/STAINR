import os
import timm
import h5py
import torch
import numpy as np
from torchvision import transforms
from PIL import Image
import cv2
import scanpy as sc


def extract_imgs(cancer, data_dir, save_dir, r=112):
    os.makedirs(save_dir, exist_ok=True)
    wsi_path = os.path.join(data_dir, cancer, 'original', 'wsi')
    adata_path = os.path.join(data_dir, cancer, 'adata_processed')
    for sample in os.listdir(adata_path):
        sample_id = str(sample.split('.')[0])
        wsi_dir = os.path.join(wsi_path, sample_id + '.tif')
        adata_dir = os.path.join(adata_path, sample)

        img = cv2.imread(wsi_dir, cv2.IMREAD_COLOR)
        h, w, _ = img.shape
        adata = sc.read_h5ad(adata_dir)
        coords = adata.obsm['spatial']
        barcodes = adata.obs_names.tolist()

        h5py_patches = []
        h5py_coords = []
        h5py_barcodes = []

        for i, (barcode, (x, y)) in enumerate(zip(barcodes, coords)):
            x1, x2 = max(x - r, 0), min(x + r, w)
            y1, y2 = max(y - r, 0), min(y + r, h)
            patch = img[int(y1):int(y2), int(x1):int(x2)].copy()
            patch = cv2.resize(patch, (224, 224), interpolation=cv2.INTER_LINEAR)

            h5py_patches.append(patch)
            h5py_coords.append([x, y])
            h5py_barcodes.append(barcode)

        h5py_patches = np.stack(h5py_patches, axis=0)
        h5py_coords = np.array(h5py_coords, dtype=np.float32)
        h5py_barcodes = np.array(h5py_barcodes, dtype='S')
        with h5py.File(os.path.join(save_dir, sample_id + '.h5'), "w") as f:
            f.create_dataset("patches", data=h5py_patches)
            f.create_dataset("coords", data=h5py_coords)
            f.create_dataset("barcodes", data=h5py_barcodes)

def save_patch_embedding(data_dir, cancer, FM_weight_dir, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    uni = timm.create_model("vit_large_patch16_224", img_size=224, patch_size=16, init_values=1e-5, num_classes=0, dynamic_img_size=True)
    uni.load_state_dict(torch.load(FM_weight_dir, map_location="cpu"), strict=True)
    uni.cuda()
    uni.eval()

    transform = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
    h5_path = os.path.join(data_dir, cancer, 'patch_measured_112')
    for sample in os.listdir(h5_path):
        with h5py.File(os.path.join(h5_path, sample), 'r') as f:
            # barcodes = f['barcodes'][:].flatten().astype(str).tolist()
            imgs = f['patches'][:]

        all_emb = []
        for img in imgs:
            img = Image.fromarray(img)
            img = transform(img).unsqueeze(dim=0).cuda()
            with torch.no_grad():
                emb = uni(img).squeeze(0).cpu().numpy()
                all_emb.append(emb)

        all_emb = np.stack(all_emb, axis=0)  # shape: (N, D)

        with h5py.File(os.path.join(h5_path, sample), 'a') as f:
            f.create_dataset('embedding', data=all_emb)

if __name__ == '__main__':
    cancer = 'PRAD'
    data_dir = r'D:\Projects\ST\STAINR-main\data'

    extract_imgs(
        cancer=cancer,
        data_dir=data_dir,
        save_dir=os.path.join(data_dir, cancer, 'patch_measured_112'),
    )

    save_patch_embedding(
        data_dir=data_dir,
        cancer=cancer,
        FM_weight_dir=r'D:\pretrained_weight/UNIv1.bin',
        save_dir=os.path.join(data_dir, cancer, 'patch_measured_112')
    )
