import os
import torch
from tqdm import tqdm
import numpy as np
from datetime import datetime
from torch.optim.lr_scheduler import StepLR

from model import GAT_INR
from config import get_args
from utils_dataset.dataloader import MultiModalityLoader
from utils_train import AvgMeter, setup_logger, metrics

def train_one_epoch(epoch, model, train_loader, optimizer):
    model.train()
    train_loss_meter = AvgMeter('Train Loss')
    pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1} [Training]")
    for batch_idx, batch in enumerate(pbar):
        Graph_ST = batch['Graph_ST'].cuda()
        exp = batch['exp'].cuda()
        out = model(Graph_ST, exp)
        loss_recon = out['loss_recon']
        loss_recon.backward()
        optimizer.step()
        optimizer.zero_grad()
        train_loss_meter.update(loss_recon.item())

    return {
        'train_loss': train_loss_meter
    }

def val_one_epoch(epoch, model, val_loader, sample_id_list, val_idx_list):
    output_cache = []
    model.eval()
    Val_loss_meter = AvgMeter('Val Loss')
    pbar = tqdm(val_loader, desc=f"Epoch {epoch + 1} [Val]")
    for batch_idx, batch in enumerate(pbar):
        Graph_ST = batch['Graph_ST'].cuda()
        exp = batch['exp'].cuda()
        out = model(Graph_ST, exp)
        loss_recon = out['loss_recon']
        Val_loss_meter.update(loss_recon.item())
        output_cache.append({
            "y_raw": exp.detach().cpu().numpy(),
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
        'val_loss': Val_loss_meter,
        'scores': scores,
        'mean_pcc': np.mean(pcc),
    }

if __name__ == '__main__':
    args = get_args()
    mode_name = args.mode_graphExp
    cancer = args.Cancer

    checkpoints_dir = os.path.join(args.checkpoints_dir, cancer, '3D', mode_name, 'AE_stage_1')
    os.makedirs(checkpoints_dir, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d-%H%M%S')
    log_name = os.path.join(checkpoints_dir, f'log_GAT_INR_{ts}.txt')
    logger = setup_logger(log_name)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for k, v in sorted(vars(args).items()):
        logger.info("arg %s = %r", k, v)

    data_dict = MultiModalityLoader(args=args)
    train_loader = data_dict['train_loader']
    val_loader = data_dict['val_loader']


    model = GAT_INR(
        n_genes=data_dict['n_genes'],
        decoder_act='none'
    ).to(device)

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

        logger.info(f"Epoch: {epoch + 1},"
                    f" Total Loss: {train_out['train_loss'].avg:.3f},")

        if (epoch + 1) % 20 == 0:
            val_out = val_one_epoch(
                epoch=epoch,
                model=model,
                val_loader=val_loader,
                sample_id_list=data_dict['sample_id_list'],
                val_idx_list=data_dict['val_idx_list']
            )
            logger.info(f"Epoch: {epoch + 1},"
                        f" Val Loss: {val_out['val_loss'].avg:.3f},")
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