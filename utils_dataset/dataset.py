import os.path
import numpy as np
import torch
from sklearn.neighbors import kneighbors_graph, NearestNeighbors
from scipy.sparse import issparse
from torch.utils.data import Dataset
from torch_geometric.data import Dataset as GraphDataset
import scanpy as sc
import h5py
from torch_geometric.data import Data

# for teacher model
class GraphSTDataset(GraphDataset):
    def __init__(self,
                 adata_list,
                 sample_id_list,
                 n_neighbor_st=8
    ):
        super(GraphSTDataset, self).__init__()

        self.cells = []
        self.n_genes = adata_list[0].shape[1]

        for slice_i, (adata, sid) in enumerate(zip(adata_list, sample_id_list)):
            if issparse(adata.X):
                raw_exp = adata.X.toarray()
            else:
                raw_exp = adata.X
            raw_exp = torch.tensor(raw_exp, dtype=torch.float)

            adj = kneighbors_graph(adata.obsm['spatial'], n_neighbor_st, mode='connectivity', n_jobs=8, include_self=False)
            adj = adj.tocoo()
            neighbors_dict = {}
            for i, j in zip(adj.row, adj.col):
                neighbors_dict.setdefault(i, []).append(j)

            n_cells = raw_exp.shape[0]
            for idx in range(n_cells):
                neigh_idxs = neighbors_dict.get(idx, [])
                if len(neigh_idxs) == 0:
                    node_feats = raw_exp[idx].unsqueeze(0)
                    sub_edge_index = torch.zeros((2, 0), dtype=torch.long)
                else:
                    neigh_idxs = torch.tensor(neigh_idxs, dtype=torch.long)
                    node_idxs = torch.cat([torch.tensor([idx]), neigh_idxs])
                    node_feats = raw_exp[node_idxs]

                    src = [0] * len(neigh_idxs) + list(range(1, len(neigh_idxs) + 1))
                    dst = list(range(1, len(neigh_idxs) + 1)) + [0] * len(neigh_idxs)
                    sub_edge_index = torch.tensor([src, dst], dtype=torch.long)

                self.cells.append({
                    'Graph_ST': Data(x=node_feats, edge_index=sub_edge_index),
                    'exp': raw_exp[idx],
                    'sample_id': sid,
                })

    def __len__(self):
        return len(self.cells)

    def __getitem__(self, idx):
        return self.cells[idx]


# for student model
class MultiModalityDataset(Dataset):
    def __init__(self,
                 data_dir,
                 adata_list,
                 sample_id_list,
                 cancer,
                 coord_type='original',
                 image_feature_type='patch_measured_112',
                 get_graphExp=False,
                 mode_graphExp='selflocal',
                 k_neighbors=8,
                 get_latent=False,
                 coord_norm=False,
                 ):
        super().__init__()
        self.get_latent = get_latent
        self.get_graphExp = get_graphExp
        self.mode_graphExp = mode_graphExp
        self.k_neighbors = k_neighbors

        if self.get_graphExp and self.mode_graphExp != 'selflocal':
            raise ValueError("Currently only mode_graphExp='selflocal' is supported.")

        self.raw_exp = []
        self.coord_all = []
        self.spatial_all = []
        self.patch_features = []
        self.latents = {}
        self.cells = []

        self.slice_start_indices = []
        self.slice_lengths = []
        self.slice_id_per_row = []
        self.cur_barcodes_per_slice = []

        running_offset = 0
        for slice_i, adata in enumerate(adata_list):
            barcodes_st = np.array(adata.obs_names.tolist(), dtype=str)
            self.cur_barcodes_per_slice.append(barcodes_st)

            raw_exp = adata.X.toarray() if issparse(adata.X) else adata.X
            self.raw_exp.append(raw_exp)

            if coord_type == 'pixel':
                coord = adata.obsm['spatial']
            elif coord_type == 'relative':
                coord = adata.obs.loc[:, ['array_col', 'array_row']].astype(float).to_numpy() / 77.0
            elif coord_type == 'original':
                coord = adata.obs.loc[:, ['array_col', 'array_row']].astype(float).to_numpy()
            else:
                raise ValueError('coord must be pixel, relative or original')
            slice_col = np.full((coord.shape[0], 1), slice_i * 10.0, dtype=float)
            coord = np.hstack([coord, slice_col])
            self.coord_all.append(coord)

            spatial = adata.obsm['spatial']
            self.spatial_all.append(spatial)

            sample_id = sample_id_list[slice_i]
            patch_emb_dir = os.path.join(data_dir, cancer, image_feature_type, sample_id + '.h5')
            with h5py.File(patch_emb_dir, 'r') as f:
                embeddings = f['embedding'][:]
                barcodes_all = f['barcodes'][:].astype(str)

            idx_map = {b: i for i, b in enumerate(barcodes_all)}
            indices = np.fromiter((idx_map[b] for b in barcodes_st), dtype=np.int64, count=len(barcodes_st))
            assert np.all(indices >= 0) and indices.shape[0] == len(barcodes_st), "barcode error"
            self.patch_features.append(embeddings[indices])

            if get_latent:
                latent_dir = os.path.join(data_dir, cancer, 'adata_latent_all_Decoder', mode_graphExp, f'{sample_id}.h5')
                with h5py.File(latent_dir, "r") as f:
                    for k in f.keys():
                        arr = f[k][:]
                        self.latents.setdefault(k, []).append(arr[indices])

            if get_graphExp:
                n_i = raw_exp.shape[0]
                self.slice_start_indices.append(running_offset)
                self.slice_lengths.append(n_i)
                self.slice_id_per_row.extend([slice_i] * n_i)
                running_offset += n_i

        self.raw_exp = np.concatenate(self.raw_exp, axis=0)
        self.coord_all = np.concatenate(self.coord_all, axis=0)
        self.spatial_all = np.concatenate(self.spatial_all, axis=0)
        self.patch_features = np.concatenate(self.patch_features, axis=0)
        self.n_genes = self.raw_exp.shape[1]

        if coord_norm:
            self.coord_all = self.normalize_coord_INR(self.coord_all)

        if len({self.raw_exp.shape[0], self.coord_all.shape[0], self.spatial_all.shape[0], self.patch_features.shape[0]}) != 1:
            raise Exception('check shape!')


        if get_latent:
            for k, v in self.latents.items():
                self.latents[k] = np.concatenate(v, axis=0)
                setattr(self, k, self.latents[k])
                setattr(self, f"{k}_length", self.latents[k].shape[1])

        if get_graphExp:
            self.slice_id_per_row = np.asarray(self.slice_id_per_row, dtype=np.int64)
            self._build_selflocal_graph()

    def normalize_coord_INR(self, coord):
        # coords: (N, 3)
        mins = coord.min(axis=0, keepdims=True)
        maxs = coord.max(axis=0, keepdims=True)
        coord = (coord - mins) / (maxs - mins + 1e-8)  # [0, 1]
        coord = coord * 2.0 - 1.0  # [-1, 1]
        return coord

    def _slice_global_range(self, slice_i: int):
        start = self.slice_start_indices[slice_i]
        end = start + self.slice_lengths[slice_i]
        return start, end

    def _build_selflocal_graph(self):
        N = self.raw_exp.shape[0]
        self.cells = []

        num_slices = len(self.slice_start_indices)
        for slice_i in range(num_slices):
            start, end = self._slice_global_range(slice_i)
            idx_range = np.arange(start, end)
            if len(idx_range) == 0:
                continue

            spatial_slice = self.spatial_all[start:end]

            adj = kneighbors_graph(
                spatial_slice,
                n_neighbors=self.k_neighbors,
                mode='connectivity',
                n_jobs=8,
                include_self=False
            )

            for local_i, global_i in enumerate(idx_range):
                neighbors_local = adj[local_i].indices

                if neighbors_local.size == 0:
                    node_feats = np.expand_dims(self.raw_exp[global_i], axis=0)
                    edge_index = torch.zeros((2, 0), dtype=torch.long)
                else:
                    neighbors_global = start + neighbors_local
                    neigh_feats = self.raw_exp[neighbors_global]
                    node_feats = np.vstack([self.raw_exp[global_i], neigh_feats])

                    n_neigh = len(neighbors_global)
                    src = [0] * n_neigh + list(range(1, n_neigh + 1))
                    dst = list(range(1, n_neigh + 1)) + [0] * n_neigh
                    edge_index = torch.tensor([src, dst], dtype=torch.long)

                data = Data(
                    x=torch.tensor(node_feats, dtype=torch.float32),
                    edge_index=edge_index
                )
                self.cells.append(data)

        assert len(self.cells) == N, "cells length mismatch with raw_exp"

    def __len__(self):
        return self.raw_exp.shape[0]

    def __getitem__(self, idx):
        coord = torch.Tensor(self.coord_all[idx]).float()
        raw_exp = torch.Tensor(self.raw_exp[idx]).float()
        image_feature = torch.Tensor(self.patch_features[idx]).float()

        item = {
            'coord': coord,
            'exp': raw_exp,
            'image_feature': image_feature,
        }
        if self.get_latent:
            latent_dict = {k: torch.tensor(v[idx], dtype=torch.float32) for k, v in self.latents.items()}
            item['latents'] = latent_dict
        if self.get_graphExp:
            item['Graph_ST'] = self.cells[idx]

        return item