import os.path
from itertools import accumulate
from sklearn.model_selection import train_test_split
import scanpy as sc
from torch_geometric.loader import DataLoader as GraphDataloader
from torch.utils.data import DataLoader as TorchDataLoader
from utils_dataset.dataset import MultiModalityDataset, GraphSTDataset


def MultiModalityLoader(args):
    train_adata_list = []
    val_adata_list = []
    test_adata_list = []
    val_idx_list = []
    test_idx_list = []

    adata_list= []
    sample_id_list = []

    adata_dir = os.path.join(args.data_dir, args.Cancer, 'adata_processed')
    for sample in os.listdir(adata_dir):
        sample_id = str(sample.split('.')[0])
        sample_id_list.append(sample_id)
        adata = sc.read_h5ad(os.path.join(adata_dir, sample))
        adata_list.append(adata)

    for sample_id, adata in zip(sample_id_list, adata_list):
        train_idx, val_idx = train_test_split(list(range(len(adata))), test_size=args.val_proportion, random_state=args.seed)
        adata_train, adata_val = adata[train_idx, :], adata[val_idx, :]
        train_adata_list.append(adata_train)
        val_adata_list.append(adata_val)
        val_idx_list.append(len(adata_val))
        test_adata_list.append(adata)
        test_idx_list.append(len(adata))

    val_idx_list = [0] + list(accumulate(val_idx_list))
    test_idx_list = [0] + list(accumulate(test_idx_list))

    if not args.get_graphExp:
        train_dataset = MultiModalityDataset(
            data_dir=args.data_dir,
            adata_list=train_adata_list,
            sample_id_list=sample_id_list,
            cancer=args.Cancer,
            coord_type=args.coord,
            image_feature_type=args.image_feature_type,
            get_graphExp=args.get_graphExp,
            mode_graphExp=args.mode_graphExp,
            get_latent=args.get_latent,
            coord_norm=args.coord_norm,
        )
        val_dataset = MultiModalityDataset(
            data_dir=args.data_dir,
            adata_list=val_adata_list,
            sample_id_list=sample_id_list,
            cancer=args.Cancer,
            coord_type=args.coord,
            image_feature_type=args.image_feature_type,
            get_graphExp=args.get_graphExp,
            mode_graphExp=args.mode_graphExp,
            get_latent=args.get_latent,
            coord_norm=args.coord_norm,
        )
        test_dataset = MultiModalityDataset(
            data_dir=args.data_dir,
            adata_list=test_adata_list,
            sample_id_list=sample_id_list,
            cancer=args.Cancer,
            coord_type=args.coord,
            image_feature_type=args.image_feature_type,
            get_graphExp=args.get_graphExp,
            mode_graphExp=args.mode_graphExp,
            get_latent=args.get_latent,
            coord_norm=args.coord_norm,
        )
        train_loader = TorchDataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        val_loader = TorchDataLoader(val_dataset, batch_size=128, shuffle=False)
        test_loader = TorchDataLoader(test_dataset, batch_size=128, shuffle=False)
    else:
        train_dataset = GraphSTDataset(
            adata_list=train_adata_list,
            sample_id_list=sample_id_list,
            n_neighbor_st=8,
        )
        val_dataset = GraphSTDataset(
            adata_list=val_adata_list,
            sample_id_list=sample_id_list,
            n_neighbor_st=8,
        )
        test_dataset = GraphSTDataset(
            adata_list=test_adata_list,
            sample_id_list=sample_id_list,
            n_neighbor_st=8,
        )
        train_loader = GraphDataloader(train_dataset, batch_size=args.batch_size, shuffle=True)
        val_loader = GraphDataloader(val_dataset, batch_size=128, shuffle=False)
        test_loader = GraphDataloader(test_dataset, batch_size=128, shuffle=False)

    n_genes = train_dataset.n_genes
    return {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'test_loader': test_loader,
        'n_genes': n_genes,
        'sample_id_list': sample_id_list,
        'test_adata_list': test_adata_list,
        'val_idx_list': val_idx_list,
        'test_idx_list': test_idx_list,
    }