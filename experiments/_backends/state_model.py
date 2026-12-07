"""Target-withheld architectures extracted from the completed Figure 5 runs."""
import torch
from torch import nn
from torch.nn import functional as F
from Training import Config, TrafficMAE

def numerical_features(target):
    if target not in ('speed', 'flow', 'density'):
        raise ValueError('Unknown state target')
    current = target.capitalize()
    forbidden = {current, 'Previous_' + current}
    return tuple(name for name in (*Config.NUM_FEATURES, 'Speed') if name not in forbidden)



class ContemporaneousTransformer(nn.Module):
    def __init__(self, cardinalities, seed, target, checkpoint=None):
        super().__init__()
        torch.manual_seed(seed)
        base = TrafficMAE(len(Config.NUM_FEATURES), cardinalities, Config())
        if checkpoint is not None:
            base.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        self.feature_names = numerical_features(target)
        self.head = base.travel_time_head
        original = dict(zip(Config.NUM_FEATURES, base.num_embeddings))
        self.numerical = nn.ModuleList([
            original[name] if name != 'Speed' else nn.Linear(1, base.config.EMBED_DIM)
            for name in self.feature_names
        ])
        self.categorical = base.cat_embeddings
        self.cls = base.cls_token
        self.encoder = base.transformer

    def forward(self, num, cat):
        if num.shape[1] != len(self.feature_names) or cat.shape[1] != len(Config.CAT_FEATURES):
            raise ValueError('Incorrect same-time focal schema')
        tokens = [layer(num[:, i:i+1]) for i, layer in enumerate(self.numerical)]
        tokens.extend(layer(cat[:, i]) for i, layer in enumerate(self.categorical))
        encoded = self.encoder(torch.cat([
            self.cls.expand(len(num), -1, -1), torch.stack(tokens, dim=1)], dim=1))
        return self.head(encoded[:, 0])



class ContemporaneousMLP(nn.Module):
    def __init__(self, numerical_count, cardinalities, cfg):
        super().__init__()
        self.cardinalities=tuple(cardinalities)
        width=numerical_count+sum(cardinalities)
        layers=[]
        for _ in range(cfg['depth']):
            layers.extend([nn.Linear(width,cfg['hidden_dim']),nn.BatchNorm1d(cfg['hidden_dim']),
                nn.ReLU(),nn.Dropout(cfg['dropout'])])
            width=cfg['hidden_dim']
        self.network=nn.Sequential(*layers,nn.Linear(width,1))

    def forward(self,num,cat):
        categories=[F.one_hot(cat[:,i],size).float() for i,size in enumerate(self.cardinalities)]
        return self.network(torch.cat([num,*categories],dim=1))
