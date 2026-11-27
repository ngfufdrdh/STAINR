import os
import torch
from tqdm import tqdm
import numpy as np
import h5py

from model import GAT_INR
from config import get_args
from utils_dataset.dataloader import MultiModalityLoader

def save_latent_all_Decoder(model, test_loader, test_idx_list, sample_id_list, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    latent_all_levels = None
    model.eval()
    for batch_idx, batch in enumerate(tqdm(test_loader)):
        Graph_ST = batch['Graph_ST'].cuda()
        exp = batch['exp'].cuda()
        out_dict = model(Graph_ST, exp)
        latent_all_Decoder = out_dict['latent_all_Decoder']
        if latent_all_levels is None:
            latent_all_levels = [[] for _ in range(len(latent_all_Decoder))]
        for i, latent in enumerate(latent_all_Decoder):
            latent_all_levels[i].append(latent.detach().cpu().numpy())
    latent_all_levels = [np.concatenate(lv, axis=0) for lv in latent_all_levels]

    assert len(test_idx_list) == len(sample_id_list) + 1

    for i, sample_id in enumerate(tqdm(sample_id_list, desc="Saving per-sample H5")):
        idx_start = test_idx_list[i]
        idx_end = test_idx_list[i + 1]

        sample_path = os.path.join(save_dir, f"{sample_id}.h5")
        with h5py.File(sample_path, "w") as f:
            for j, latent_all in enumerate(latent_all_levels):
                latent_slice = latent_all[idx_start:idx_end]
                f.create_dataset(
                    f"latent_{j+1}",
                    data=latent_slice,
                    compression="gzip"
                )

if __name__ == '__main__':
    args = get_args()
    cancer = args.Cancer
    mode_name = args.mode_graphExp
    checkpoints_dir = os.path.join(args.checkpoints_dir, cancer, '3D', mode_name, 'AE_stage_1')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data_dict = MultiModalityLoader(args=args)

    model = GAT_INR(
        n_genes=data_dict['n_genes'],
        decoder_act='none'
    )
    checkpoint = torch.load(os.path.join(checkpoints_dir, 'best_model_20261127-133149.ckpt'), map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)

    test_loader = data_dict['test_loader']
    test_idx_list = data_dict['test_idx_list']
    save_latent_all_Decoder(
        model=model,
        test_loader=test_loader,
        test_idx_list=test_idx_list,
        sample_id_list=data_dict['sample_id_list'],
        save_dir=os.path.join(args.data_dir, args.Cancer, 'adata_latent_all_Decoder', mode_name)
    )
