import argparse

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method_name', type=str, default='STAINR')


    parser.add_argument('--Cancer', type=str, default='PRAD')
    parser.add_argument('--num_slices', type=int, default=7)
    parser.add_argument('--data_dir', type=str, default=r'D:\Projects\ST\STAINR-main\data')

    parser.add_argument('--checkpoints_dir', type=str, default=r'D:\Projects\ST\STAINR-main/checkpoints')

    parser.add_argument('--val_proportion', type=float, default=0.3)

    # for model
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=600)
    parser.add_argument('--lr', type=float, default=1e-4)

    parser.add_argument('--coord', type=str, default='original', help='coord type')
    parser.add_argument('--coord_norm', type=bool, default=False, help='norm coord to [-1, 1]')
    parser.add_argument('--image_feature_type', type=str, default='patch_measured_112', help='dir for image embedding')
    parser.add_argument('--get_latent', type=bool, default=True, help='for kd')  # stage 1: False; stage 2: True

    parser.add_argument('--get_graphExp', type=bool, default=False)    # stage 1: True; stage 2: False
    parser.add_argument('--mode_graphExp', type=str, default='selflocal')
    parser.add_argument('--connect_crosssample_intrasample', type=bool, default=False)

    # param for decoder
    parser.add_argument('--decoder_hidden_dim', type=int, default=[256, 512, 1024])
    parser.add_argument('--decoder_act', type=str, default=['relu', 'relu', 'relu'], help='relu; leaky_relu; gelu; none')
    parser.add_argument('--decoder_dropout', type=bool, default=False)

    # param for multimodality model
    parser.add_argument('--latent_dim', type=int, default=256)

    # param for kd
    parser.add_argument('--weight_recon', type=float, default=1.0)
    parser.add_argument('--weight_kd', type=float, default=0.2)
    parser.add_argument('--distill_layers', type=str, default=['latent_4'], help="['latent_1', 'latent_2', 'latent_3', 'latent_4']")
    parser.add_argument('--use_kd_adapter', type=bool, default=True)


    parser.add_argument('--save_recon_adata', type=bool, default=True)


    args = parser.parse_args()
    return args
