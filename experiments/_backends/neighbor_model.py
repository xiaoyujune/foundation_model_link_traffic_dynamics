"""Figure 7 architectures; the public runner enables only the snapshot context."""
import torch
from torch import nn
from torch.nn import functional as F
from Training import Config
from .spatial_model import FullSpatialEstimator
REMOVED = ('Previous_Speed', 'Flow', 'Previous_Flow', 'Density', 'Previous_Density')

class NeighborTransformer(nn.Module):
    def __init__(self, cardinalities, seed, history_steps, horizons, context, checkpoint=None):
        super().__init__()
        pretrained = FullSpatialEstimator(cardinalities, seed=seed)
        if checkpoint is not None:
            pretrained.load_state_dict(
                torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        self.numerical = nn.ModuleList(
            layer for name, layer in zip(Config.NUM_FEATURES, pretrained.base.num_embeddings)
            if name not in REMOVED
        )
        self.categorical = pretrained.base.cat_embeddings
        self.cls = pretrained.base.cls_token
        self.encoder = pretrained.base.transformer
        self.neighbor = pretrained.neighbor_embeddings
        self.missing = pretrained.na_embeddings
        width = pretrained.base.config.EMBED_DIM
        self.age = nn.Parameter(torch.zeros(history_steps, width))
        self.head = nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, horizons))
        self.active_steps = dict(focal_only=0, snapshot=1, history=history_steps)[context]

    def forward(self, num, cat, neighbors, present):
        focal = [layer(num[:, i:i + 1]) for i, layer in enumerate(self.numerical)]
        focal.extend(layer(cat[:, i]) for i, layer in enumerate(self.categorical))
        pieces = [self.cls.expand(len(num), -1, -1), torch.stack(focal, dim=1)]
        if self.active_steps:
            values = neighbors[:, :self.active_steps]
            observed = present[:, :self.active_steps]
            tokens = []
            for i, layer in enumerate(self.neighbor):
                token = layer(torch.stack([values[:, :, i], observed[:, :, i].float()], dim=-1))
                tokens.append(torch.where(observed[:, :, i, None], token, self.missing[i]))
            spatial = torch.stack(tokens, dim=2) + self.age[None, :self.active_steps, None, :]
            pieces.append(spatial.flatten(1, 2))
        encoded = self.encoder(torch.cat(pieces, dim=1))
        return self.head(encoded[:, 0])


class DeepMLP(nn.Module):
    def __init__(self, numerical_count, cardinalities, history_steps, horizons, cfg):
        super().__init__()
        self.cardinalities = cardinalities
        inputs = numerical_count + sum(cardinalities) + history_steps * 12
        layers = []
        for _ in range(cfg['mlp_depth']):
            width = cfg['mlp_width']
            layers.extend([nn.Linear(inputs, width), nn.BatchNorm1d(width), nn.ReLU(),
                           nn.Dropout(cfg['mlp_dropout'])])
            inputs = width
        self.network = nn.Sequential(*layers, nn.Linear(inputs, horizons))

    def forward(self, num, cat, neighbors, present):
        categories = [F.one_hot(cat[:, i], size).float() for i, size in enumerate(self.cardinalities)]
        return self.network(torch.cat([num, *categories, neighbors.flatten(1), present.flatten(1)], dim=1))
