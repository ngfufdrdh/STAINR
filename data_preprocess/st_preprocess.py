import os
import scanpy as sc
import anndata as ad


def alleviate_batch_effect_for_Dataset(adata_dir, n_top_hvg, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    adata_list = []
    sample_id_list = []
    for sample in os.listdir(adata_dir):
        sample_id = str(sample.split('.')[0])
        sample_id_list.append(sample_id)
        adata = sc.read_h5ad(os.path.join(adata_dir, sample))
        adata.obsm.pop('annotation', None)
        adata.obsm.pop('r', None)
        adata.obs['_orig_barcode'] = adata.obs_names.astype(str).values
        adata_list.append(adata)

    for a in adata_list:
        a.var_names_make_unique()

    common = list(set.intersection(*[set(a.var_names) for a in adata_list]))
    print(f'find {len(common)} genes')
    common.sort()
    adatas = [a[:, common].copy() for a in adata_list]
    adata = ad.concat(adatas, label="batch", keys=sample_id_list, join="inner", index_unique="-")

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=n_top_hvg, batch_key="batch")
    adata = adata[:, adata.var.highly_variable].copy()

    sc.pp.combat(adata, key="batch")

    batches = adata.obs["batch"].astype("category")
    adata_list = []
    for b in batches.cat.categories:
        adata_ = adata[batches == b].copy()
        adata_.obs_names = adata_.obs['_orig_barcode'].astype(str).values
        adata_.obs.drop(columns=["_orig_barcode"], inplace=True, errors="ignore")
        adata_list.append(adata_)

    for (adata, sample_id) in zip(adata_list, sample_id_list):
        adata.write(os.path.join(save_dir, f'{sample_id}.h5ad'))



if __name__ == '__main__':
    alleviate_batch_effect_for_Dataset(
        adata_dir=r'D:\Projects\ST\STAINR-main\data\PRAD\original\adata',
        n_top_hvg=5000,
        save_dir=r'D:\Projects\ST\STAINR-main\data\PRAD/adata_processed'
    )

    adata = sc.read_h5ad(r'D:\Projects\ST\STAINR-main\data\PRAD\adata_processed/MEND154.h5ad')
    print()