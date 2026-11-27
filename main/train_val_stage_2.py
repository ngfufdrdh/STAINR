import os
import torch
from tqdm import tqdm
import numpy as np
from torch.optim.lr_scheduler import StepLR
from collections import defaultdict
from datetime import datetime
from utils_train import AvgMeter, setup_logger, metrics, to_device, get_model
from utils_dataset.dataloader import MultiModalityLoader
from config import get_args

def train_one_epoch(epoch, model, train_loader, optimizer):
    model.train()
    loss_meters = defaultdict(lambda: AvgMeter())
    pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1} [Training]")
    for batch_idx, batch in enumerate(pbar):
        batch = to_device(batch, device)
        out = model(batch)
        if batch_idx == 0 and model.adapters is not None:
            optimizer.add_param_group({'params': model.adapters.parameters()})
        losses = {k: v for k, v in out.items() if 'loss' in k}
        loss = out['loss']
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        for k, v in losses.items():
            loss_meters[k].update(v.item())

    return {
        'train_loss': {k: v.avg for k, v in loss_meters.items()}
    }

def val_one_epoch(epoch, model, val_loader, sample_id_list, val_idx_list):
    output_cache = []
    model.eval()
    loss_meters = defaultdict(lambda: AvgMeter())
    pbar = tqdm(val_loader, desc=f"Epoch {epoch + 1} [Val]")
    for batch_idx, batch in enumerate(pbar):
        batch = to_device(batch, device)
        out = model(batch)
        losses = {k: v for k, v in out.items() if 'loss' in k}
        for k, v in losses.items():
            loss_meters[k].update(v.item())
        output_cache.append({
            "y_raw": batch['exp'].detach().cpu().numpy(),
            "y_pred": out['out_recon'].detach().cpu().numpy(),
        })
    all_y_raw = np.concatenate([x["y_raw"] for x in output_cache], axis=0)
    all_pred = np.concatenate([x["y_pred"] for x in output_cache], axis=0)

    pcc = []
    for i, sample_id in enumerate(sample_id_list):
        idx_start = val_idx_list[i]
        idx_end = val_idx_list[i + 1]
        y_raw = all_y_raw[idx_start:idx_end]
        y_pred = all_pred[idx_start:idx_end]
        scores = metrics(y_raw, y_pred)
        logger.info(f'Val Sample: {sample_id}')
        for k, v in scores.items():
            logger.info(f"{k}: {v:.4f}")
            if k == 'val/pearsonr':
                pcc.append(v)

    scores = metrics(all_y_raw, all_pred)
    return {
        'val_loss':  {k: v.avg for k, v in loss_meters.items()},
        'scores': scores,
        'mean_pcc': np.mean(pcc),
    }

def save_recon_adata(
        model,
        test_loader,
        save_path,
        sample_id_list,
        test_adata_list,
        test_idx_list,
):
    os.makedirs(save_path, exist_ok=True)
    recon_exp_all = []
    model.eval()
    pbar = tqdm(test_loader)
    for batch_idx, batch in enumerate(pbar):
        batch = to_device(batch)
        out_dict = model(batch, compute_loss=False)
        recon_exp_all.append(out_dict['out_recon'].detach().cpu().numpy())
    recon_exp_all = np.concatenate(recon_exp_all, axis=0)
    for i, (adata_original, sample_id) in enumerate(zip(test_adata_list, sample_id_list)):
        start_idx = test_idx_list[i]
        end_idx = test_idx_list[i+1]
        recon_exp = recon_exp_all[start_idx:end_idx]
        recon_adata = adata_original.copy()
        recon_adata.X = recon_exp
        recon_adata.write(os.path.join(save_path, f'{sample_id}.h5ad'))



if __name__ == '__main__':
    args = get_args()
    mode_name = args.mode_graphExp
    cancer = args.Cancer

    checkpoints_dir = os.path.join(args.checkpoints_dir, cancer, '3D', mode_name, f'{args.method_name}_{args.weight_kd}')
    os.makedirs(checkpoints_dir, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d-%H%M%S')
    log_name = os.path.join(checkpoints_dir, f'log_{args.method_name}_{args.weight_kd}_{ts}.txt')
    logger = setup_logger(log_name)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for k, v in sorted(vars(args).items()):
        logger.info("arg %s = %r", k, v)

    data_dict = MultiModalityLoader(args=args,)

    train_loader = data_dict['train_loader']
    val_loader = data_dict['val_loader']

    model = get_model(args=args, model_name=args.method_name, gene_length=data_dict['n_genes']).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = StepLR(optimizer, step_size=200, gamma=0.5)

    logger.info(f'n_genes: {data_dict["n_genes"]}')

    best_pcc = float("-inf")
    best_epoch = -1
    best_model_path = os.path.join(checkpoints_dir, f"best_model_{ts}.ckpt")

    for epoch in range(args.epochs):
        train_out = train_one_epoch(
            epoch=epoch,
            model=model,
            train_loader=train_loader,
            optimizer=optimizer
            )

        loss_dict = train_out['train_loss']
        loss_str = ', '.join([f"{k}: {v:.4f}" for k, v in loss_dict.items()])
        logger.info(f"Epoch [{epoch + 1}/{args.epochs}] | {loss_str}")

        if (epoch + 1) % 20 == 0:
            val_out = val_one_epoch(
                epoch=epoch,
                model=model,
                val_loader=val_loader,
                sample_id_list=data_dict['sample_id_list'],
                val_idx_list=data_dict['val_idx_list']
            )
            loss_dict = val_out['val_loss']
            loss_str = ', '.join([f"{k}: {v:.4f}" for k, v in loss_dict.items()])
            logger.info(f"Epoch [{epoch + 1}/{args.epochs}] | {loss_str}")

            logger.info(f'Total scores:')
            for k, v in val_out['scores'].items():
                if k == 'val/pearsonr':
                    v = val_out['mean_pcc']
                logger.info(f"{k}: {v:.4f}")

            cur_pcc = float(val_out['mean_pcc'])
            if cur_pcc > best_pcc:
                best_pcc = cur_pcc
                best_epoch = epoch + 1
                torch.save({'epoch': best_epoch, 'model_state_dict': model.state_dict()}, best_model_path)
                logger.info(f"[BEST] epoch {best_epoch} | pcc_recon={best_pcc:.4f} -> saved")

        scheduler.step()


    if args.save_recon_adata:
        save_path = os.path.join(checkpoints_dir, 'recon_adata')

        checkpoint = torch.load(best_model_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)

        save_recon_adata(
            model=model,
            test_loader=data_dict['test_loader'],
            save_path=save_path,
            sample_id_list=data_dict['sample_id_list'],
            test_adata_list=data_dict['test_adata_list'],
            test_idx_list=data_dict['test_idx_list'],
        )

