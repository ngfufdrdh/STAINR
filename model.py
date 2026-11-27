import torch.nn as nn
import torch
import numpy as np
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, GATConv


class MLP_Decoder(nn.Module):
    def __init__(
        self,
        n_genes,
        dim_in,
        hidden_dim=[256, 512, 1024],
        act=['relu', 'relu', 'none'],
        dropout=False,
        norm='BatchNorm'
    ):
        super().__init__()
        self.dropout = dropout
        self.norm = norm

        dims = [dim_in] + hidden_dim
        n_layers = len(hidden_dim)

        self.acts = self._parse_act(act, n_layers)

        self.decoder = nn.ModuleList([
            self.basic_layer(dims[i], dims[i + 1], self.acts[i])
            for i in range(n_layers)
        ])
        self.fc_out = nn.Linear(hidden_dim[-1], n_genes)

    def _parse_act(self, act, n_layers):
        if isinstance(act, str):
            acts = [act] * n_layers
        elif isinstance(act, (list, tuple)):
            if len(act) != n_layers:
                raise ValueError(
                    f'Length of act list ({len(act)}) must equal number of layers ({n_layers})'
                )
            acts = list(act)
        else:
            raise TypeError('act must be str or list/tuple of str')
        return [self._get_act(a) for a in acts]

    def _get_act(self, name):
        name = str(name).lower() if name is not None else 'none'
        if name == 'relu':
            return nn.ReLU(inplace=True)
        if name == 'leaky_relu':
            return nn.LeakyReLU(0.01, inplace=True)
        if name == 'gelu':
            return nn.GELU()
        if name in ('none', 'identity', 'null'):
            return nn.Identity()
        raise ValueError(f'Unsupported act: {name}')

    def _get_dropout(self):
        return nn.Dropout(p=0.2) if self.dropout else nn.Identity()

    def _get_norm(self, dim):
        name = str(self.norm) if self.norm is not None else 'none'
        if name == 'BatchNorm':
            return nn.BatchNorm1d(dim)
        if name == 'LayerNorm':
            return nn.LayerNorm(dim)
        if name in ('none', 'identity', 'null'):
            return nn.Identity()
        raise ValueError(f'Unsupported norm: {name}')

    def basic_layer(self, dim_in, dim_out, act_module):
        return nn.Sequential(
            nn.Linear(dim_in, dim_out),
            self._get_norm(dim_out),
            act_module,
            self._get_dropout(),
        )

    def forward(self, z):
        emb = [z]
        x = z
        for layer in self.decoder:
            x = layer(x)
            emb.append(x)
        out = self.fc_out(x)
        return {'out_recon': out, 'emb': emb}

# the first stage
class GAT_INR(torch.nn.Module):
    def __init__(self, n_genes, Encoder_hidden_dim=[512, 256], Decoder_hidden_dim=[256, 512, 1024], heads=4, decoder_act='relu'):
        super(GAT_INR, self).__init__()
        self.conv1 = GATConv(n_genes, Encoder_hidden_dim[0] // heads, heads=heads)
        self.bn1 = nn.BatchNorm1d(Encoder_hidden_dim[0])
        self.conv2 = GATConv(Encoder_hidden_dim[0], Encoder_hidden_dim[1] // heads, heads=heads)
        self.bn2 = nn.BatchNorm1d(Encoder_hidden_dim[1])
        self.decoder = MLP_Decoder(n_genes, dim_in=Encoder_hidden_dim[-1], hidden_dim=Decoder_hidden_dim, act=decoder_act)

    def calculate_loss(self, pred, gt):
        return F.mse_loss(pred, gt)

    def forward(self, data, exp):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        # x = F.leaky_relu(x)
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        # x = F.leaky_relu(x)
        z = global_mean_pool(x, batch)
        out_dict = self.decoder(z)
        out = out_dict['out_recon']
        latent_all_Decoder = out_dict['emb']

        loss_recon = self.calculate_loss(out, exp)
        loss = loss_recon
        return {
            'out_recon': out,
            'loss_recon': loss_recon,
            'latent': z,
            'latent_all_Decoder': latent_all_Decoder
        }

# the second stage
class Adapter(nn.Module):
    def __init__(self, t_dim, s_dim, use_ln=False):
        super().__init__()
        self.ln = nn.LayerNorm(t_dim) if use_ln else nn.Identity()
        self.fc1 = nn.Linear(t_dim, s_dim)

    def forward(self, x):
        x = self.ln(x)
        x = self.fc1(x)
        return x


class DenseLayer(nn.Module):
    def __init__(self, c_in, c_out, zero_init=False):
        super().__init__()
        self.linear = nn.Linear(c_in, c_out)
        # Initialization
        if zero_init:
            nn.init.zeros_(self.linear.weight.data)
        else:
            nn.init.uniform_(self.linear.weight.data, -np.sqrt(6 / (c_in + c_out)), np.sqrt(6 / (c_in + c_out)))
        nn.init.zeros_(self.linear.bias.data)

    def forward(self, node_feats):
        node_feats = self.linear(node_feats)
        return node_feats

class SineLayer(nn.Module):
    def __init__(self, c_in, c_out, bias=True, zero_init=False, omega_0=1):
        super().__init__()
        self.omega_0 = omega_0
        self.zero_init = zero_init
        self.in_features = c_in
        self.linear = nn.Linear(c_in, c_out, bias=bias)
        if self.zero_init:
            nn.init.zeros_(self.linear.weight.data)
        else:
            nn.init.uniform_(self.linear.weight.data, -np.sqrt(6 / (c_in + c_out)), np.sqrt(6 / (c_in + c_out)))
            nn.init.zeros_(self.linear.bias.data)

    def forward(self, input):
        return torch.sin(self.omega_0 * self.linear(input))



class STAINR(nn.Module):
    def __init__(self,
                 image_dim_in,
                 ST_dim_in,
                 dim_out,
                 latent_dim=256,
                 image_hidden_dim=[512, 256],
                 drop_rate=0.5,
                 # weight for kd and recon
                 a=1.0,
                 b=0.1,
                 # param for decoder
                 decoder_hidden_dim=[256, 512, 1024],
                 decoder_act=['relu', 'relu', 'none'],
                 decoder_dropout=False,
                 use_adapter=True,
                 adapter_bottleneck=256,
                 adapter_layernorm=False,
                 distill_loss_type="mse",   # "mse" or "cos"
                 distill_layers=None
                 ):
        super(STAINR, self).__init__()
        self.drop_rate = drop_rate
        self.a = a
        self.b = b

        self.use_adapter = use_adapter
        self.adapter_bottleneck = adapter_bottleneck
        self.adapter_layernorm = adapter_layernorm
        self.distill_loss_type = distill_loss_type
        self.distill_layers = distill_layers

        image_hidden_dim = [image_dim_in] + image_hidden_dim
        self.image_linear = nn.ModuleList([])
        for i in range(len(image_hidden_dim) - 1):
            self.image_linear.append(self.build_basic_layer(image_hidden_dim[i], image_hidden_dim[i + 1]))

        self.ST_linear = nn.Sequential(
            SineLayer(c_in=ST_dim_in, c_out=latent_dim),
            SineLayer(c_in=latent_dim, c_out=latent_dim),
            DenseLayer(c_in=latent_dim, c_out=latent_dim),
        )

        self.Fusion_linear = nn.Linear(in_features=latent_dim * 2, out_features=latent_dim)
        self.decoder = MLP_Decoder(
            n_genes=dim_out,
            dim_in=latent_dim,
            act=decoder_act,
            hidden_dim=decoder_hidden_dim,
            dropout=decoder_dropout,
        )

        self.adapter_built = False
        self.adapters = None

    def build_basic_layer(self, dim_in, dim_out):
        return nn.Sequential(
            nn.Linear(dim_in, dim_out),
            nn.BatchNorm1d(dim_out),
            nn.LeakyReLU(),
            nn.Dropout(p=self.drop_rate)
        )

    def calculate_loss(self, pred, gt):
        if self.distill_loss_type == "cos":
            return 1.0 - F.cosine_similarity(pred, gt, dim=-1).mean()
        return F.mse_loss(pred, gt)

    @staticmethod
    def _as_list(latents):
        if isinstance(latents, dict):
            items = sorted(latents.items())
            keys = [k for k, _ in items]
            vals = [v for _, v in items]
            return vals, keys
        return list(latents), None

    def _select_pairs(self, emb_list, latents):
        teacher_list, keys = self._as_list(latents)

        if self.distill_layers is None:
            return emb_list, teacher_list, keys

        if isinstance(self.distill_layers, (list, tuple)) and len(self.distill_layers) > 0 \
           and isinstance(self.distill_layers[0], str):
            assert keys is not None, "when distill_layers is str，latents should be dict。"
            key2idx = {k: i for i, k in enumerate(keys)}
            sel_idx = [key2idx[k] for k in self.distill_layers if k in key2idx]
            stu_sel = [emb_list[i] for i in sel_idx]
            tea_sel = [teacher_list[i] for i in sel_idx]
            sel_keys = [keys[i] for i in sel_idx]
            return stu_sel, tea_sel, sel_keys

        sel_idx = list(self.distill_layers)
        stu_sel = [emb_list[i] for i in sel_idx]
        tea_sel = [teacher_list[i] for i in sel_idx]
        sel_keys = [keys[i] for i in sel_idx] if keys is not None else None
        return stu_sel, tea_sel, sel_keys

    def _build_adapters_if_needed(self, stu_sel, tea_sel, sel_keys=None):
        if self.adapter_built or not self.use_adapter:
            return
        if sel_keys is not None:
            ad = {}
            for emb, lat, k in zip(stu_sel, tea_sel, sel_keys):
                t_dim = lat.shape[-1]; s_dim = emb.shape[-1]
                ad[k] = Adapter(
                    t_dim, s_dim,
                    use_ln=self.adapter_layernorm
                )
            self.adapters = nn.ModuleDict(ad)
            self._adapter_keys = list(sel_keys)
        else:
            mods = []
            for emb, lat in zip(stu_sel, tea_sel):
                t_dim = lat.shape[-1]; s_dim = emb.shape[-1]
                mods.append(Adapter(
                    t_dim, s_dim,
                    use_ln=self.adapter_layernorm
                ))
            self.adapters = nn.ModuleList(mods)
            self._adapter_keys = None

        self.adapter_built = True
        device = stu_sel[0].device
        self.adapters.to(device)

    def calculate_distill_loss(self, emb_list, latents):
        kd_loss = 0.0
        stu_sel, tea_sel, sel_keys = self._select_pairs(emb_list, latents)

        self._build_adapters_if_needed(stu_sel, tea_sel, sel_keys)

        if self.use_adapter and self.adapters is not None:
            if isinstance(self.adapters, nn.ModuleDict):
                for emb, k, tea in zip(stu_sel, sel_keys, tea_sel):
                    tea = tea.to(emb.device, non_blocking=True)
                    mapped = self.adapters[k](tea)
                    kd_loss += self.calculate_loss(emb, mapped)
            else:
                for emb, tea, adapter in zip(stu_sel, tea_sel, self.adapters):
                    tea = tea.to(emb.device, non_blocking=True)
                    mapped = adapter(tea)
                    kd_loss += self.calculate_loss(emb, mapped)
        else:
            for emb, tea in zip(stu_sel, tea_sel):
                tea = tea.to(emb.device, non_blocking=True)
                kd_loss += self.calculate_loss(emb, tea)

        return kd_loss / max(1, len(stu_sel))

    def forward(self, batch, compute_loss=True):
        image = batch['image_feature']
        coord = batch['coord']

        for layer in self.image_linear:
            image = layer(image)

        ST = self.ST_linear(coord)
        fusion_feature = torch.cat([image, ST], dim=1)
        fusion_feature = self.Fusion_linear(fusion_feature)

        out_dict = self.decoder(fusion_feature)
        out_recon = out_dict['out_recon']
        emb_list = out_dict['emb']

        outputs = {
            'out_recon': out_recon,
            'emb': emb_list,
        }

        if compute_loss and ('exp' in batch) and (batch['exp'] is not None):
            exp = batch['exp']

            loss_recon = F.mse_loss(out_recon, exp) * self.a
            loss_distill = torch.tensor(0.0, device=out_recon.device)

            if ('latents' in batch) and (batch['latents'] is not None) and self.b != 0:
                loss_distill = self.calculate_distill_loss(emb_list, batch['latents']) * self.b

            loss = loss_recon + loss_distill

            outputs.update({
                'loss': loss,
                'loss_recon': loss_recon,
                'loss_distill': loss_distill,
            })

        return outputs