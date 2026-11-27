import logging
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr
import numpy as np
from model import STAINR

def get_model(args, model_name, gene_length):
    model = None
    if model_name == 'STAINR':
        model = STAINR(
            image_dim_in=1024, ST_dim_in=3, dim_out=gene_length, latent_dim=args.latent_dim,
            decoder_hidden_dim=args.decoder_hidden_dim, decoder_act=args.decoder_act, decoder_dropout=args.decoder_dropout,
            a=args.weight_recon, b=args.weight_kd,
            use_adapter=args.use_kd_adapter, adapter_layernorm=False, distill_layers=args.distill_layers
        )
    if not model:
        raise Exception('No model named {}'.format(model_name))
    return model

class AvgMeter:
    def __init__(self, name="Metric"):
        self.name = name
        self.reset()

    def reset(self):
        self.avg, self.sum, self.count = [0] * 3

    def update(self, val, count=1):
        self.count += count
        self.sum += val * count
        self.avg = self.sum / self.count

    def __repr__(self):
        text = f"{self.name}: {self.avg:.4f}"
        return text

def setup_logger(log_file):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file, mode='w'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def _pearson_r(y_true, y_pred, mask=False):
    if mask:
        corrs = np.array([np.nan_to_num(pearsonr(y_true[i][y_true[i]>0], y_pred[i][y_true[i]>0])[0]) for i in range(y_pred.shape[0])])
    else:
        corrs = np.array([np.nan_to_num(pearsonr(y_true[i], y_pred[i])[0]) for i in range(y_pred.shape[0])])
    return corrs.mean()

def metrics(y_true, y_pred, prefix="val", fast=False):
    if isinstance(y_true, torch.Tensor) and isinstance(y_pred, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
        y_pred = y_pred.detach().cpu().numpy()
    scores = {
        f"{prefix}/mean_absolute_error": mean_absolute_error(y_true, y_pred),
        f"{prefix}/mean_squared_error": mean_squared_error(y_true, y_pred),
    }
    if not fast:
        slow_metrics = {
            f"{prefix}/pearsonr": _pearson_r(y_true, y_pred),
        }
        scores.update(slow_metrics)
    return scores

def to_device(obj, device='cuda'):
    """Recursively move tensors inside obj to the given device."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(obj).to(device)
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        t = [to_device(x, device) for x in obj]
        if isinstance(obj, tuple):  return tuple(t)
        if isinstance(obj, set):    return set(t)
        return t
    return obj