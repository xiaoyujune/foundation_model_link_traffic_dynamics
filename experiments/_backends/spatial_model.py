"""Archived neighbor-context pretraining architecture (Figure 7 prerequisite)."""
import numpy as np
import torch
from torch import nn
from Training import Config, TrafficMAE
VARIABLES = ('speed', 'flow', 'density')

class SpatialEstimator(nn.Module):
    def __init__(self, cardinalities, removed=(), seed=42, model_config=None):
        super().__init__()
        cfg = model_config or Config()
        torch.manual_seed(seed)
        self.base = TrafficMAE(len(Config.NUM_FEATURES), cardinalities, cfg)
        self.neighbor_embeddings = nn.ModuleList([
            nn.Sequential(nn.Linear(2, cfg.EMBED_DIM), nn.ReLU()) for _ in range(6)])
        self.retained = tuple(i for i, name in enumerate(Config.NUM_FEATURES) if name not in removed)
        self.removed = tuple(i for i in range(len(Config.NUM_FEATURES)) if i not in self.retained)
        self.forbidden = {variable for variable, column in
                          [('speed', 'Previous_Speed'), ('flow', 'Flow'), ('density', 'Density')]
                          if column in removed}

    def encode(self, num, cat, neighbors, presence, context, masked=False):
        if set(context) & self.forbidden or not set(context) <= set(VARIABLES):
            raise ValueError('Context includes a withheld or unknown variable')
        if num.shape[1] != len(Config.NUM_FEATURES) or neighbors.shape[1] != 6:
            raise ValueError('Wrong feature shape')
        if self.removed:
            keep = torch.ones(num.shape[1], dtype=torch.bool, device=num.device)
            keep[list(self.removed)] = False
            num = torch.where(keep[None, :], num, 0)
        focal = self.base._embed_inputs(num, cat)
        batch, count, _ = focal.shape
        retained = torch.ones(count, dtype=torch.bool, device=num.device)
        retained[list(self.removed)] = False
        mask = torch.rand(batch, count, device=num.device) < self.base.config.MASK_RATIO if masked else torch.zeros((batch, count), dtype=torch.bool, device=num.device)
        mask &= retained[None, :]
        focal = torch.where(mask[:, :, None], self.base.mask_token.expand(batch, count, -1), focal)
        enabled = torch.tensor([VARIABLES[i % 3] in context for i in range(6)], device=num.device)
        available = presence.bool() & enabled[None, :]
        safe_neighbors = torch.where(available, neighbors, 0)
        spatial = torch.stack([layer(torch.stack([safe_neighbors[:, i], available[:, i].float()], dim=1))
                               for i, layer in enumerate(self.neighbor_embeddings)], dim=1)
        tokens = torch.cat([self.base.cls_token.expand(batch, -1, -1), focal, spatial], dim=1)
        padding = torch.cat([torch.zeros(batch, 1, dtype=torch.bool, device=num.device),
                             (~retained)[None, :].expand(batch, -1), ~available], dim=1)
        encoded = self.base.transformer(tokens, src_key_padding_mask=padding)
        return encoded, mask

    def forward(self, num, cat, neighbors, presence, context=()):
        encoded, _ = self.encode(num, cat, neighbors, presence, context)
        return self.base.travel_time_head(encoded[:, 0, :]).reshape(-1)

    def reconstruction_loss(self, num, cat, neighbors, presence, context=()):
        encoded, mask = self.encode(num, cat, neighbors, presence, context, masked=True)
        features = encoded[:, 1:1 + len(Config.NUM_FEATURES) + len(Config.CAT_FEATURES)]
        loss = encoded[:, 0, :].sum() * 0
        for i in self.retained:
            selected = mask[:, i]
            if selected.any():
                pred = self.base.num_decoder_heads[i](features[:, i]).reshape(-1)
                loss = loss + torch.nn.functional.mse_loss(pred[selected], num[selected, i])
        offset = len(Config.NUM_FEATURES)
        for i, head in enumerate(self.base.cat_decoder_heads):
            selected = mask[:, offset + i]
            if selected.any():
                loss = loss + torch.nn.functional.cross_entropy(
                    head(features[:, offset + i])[selected], cat[selected, i])
        return loss

    def set_stage(self, stage, context=()):
        if stage not in ['pretrain', 'finetune']:
            raise ValueError('Wrong stage')
        self.requires_grad_(True)
        self.base.travel_time_head.requires_grad_(stage == 'finetune')
        self.base.num_decoder_heads.requires_grad_(stage == 'pretrain')
        self.base.cat_decoder_heads.requires_grad_(stage == 'pretrain')
        self.base.mask_token.requires_grad_(stage == 'pretrain')
        # Freeze inactive modules explicitly. Otherwise zero gradients can still
        # trigger AdamW decay, unintentionally shrinking unused context weights
        # before a later adaptation activates them.
        for i in self.removed:
            self.base.num_embeddings[i].requires_grad_(False)
            self.base.num_decoder_heads[i].requires_grad_(False)
        for i, layer in enumerate(self.neighbor_embeddings):
            layer.requires_grad_(VARIABLES[i % 3] in context)



class FullSpatialEstimator(SpatialEstimator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.na_embeddings = nn.ParameterList([
            nn.Parameter(torch.randn(self.base.config.EMBED_DIM) * .02) for _ in range(6)])

    def encode(self, num, cat, neighbors, presence, context, masked=False):
        if set(context) & self.forbidden or not set(context) <= set(VARIABLES):
            raise ValueError('Context includes a withheld/unknown variable')
        if num.shape[1] != 19 or neighbors.shape[1] != 6 or presence.shape != neighbors.shape:
            raise ValueError('Wrong feature shape')
        if not torch.isfinite(presence).all() or ((presence < 0) | (presence > 1)).any():
            raise ValueError('Invalid coverage')
        if self.removed:
            keep = torch.ones(19, dtype=torch.bool, device=num.device)
            keep[list(self.removed)] = False
            num = torch.where(keep[None, :], num, 0)
        focal = self.base._embed_inputs(num, cat)
        batch, count, _ = focal.shape
        retained = torch.ones(count, dtype=torch.bool, device=num.device)
        retained[list(self.removed)] = False
        mask = torch.rand(batch, count, device=num.device) < self.base.config.MASK_RATIO if masked else torch.zeros((batch, count), dtype=torch.bool, device=num.device)
        mask &= retained[None, :]
        focal = torch.where(mask[:, :, None], self.base.mask_token.expand(batch, count, -1), focal)
        enabled = torch.tensor([VARIABLES[i % 3] in context for i in range(6)], device=num.device)
        observed = (presence > 0) & enabled[None, :]
        safe_values = torch.where(observed, neighbors, 0)
        safe_coverage = torch.where(enabled[None, :], presence, 0)
        spatial = []
        for i, layer in enumerate(self.neighbor_embeddings):
            value = layer(torch.stack([safe_values[:, i], safe_coverage[:, i]], dim=1))
            spatial.append(torch.where(observed[:, i, None], value, self.na_embeddings[i][None, :]))
        tokens = torch.cat([self.base.cls_token.expand(batch, -1, -1), focal,
                            torch.stack(spatial, dim=1)], dim=1)
        # Missing ENABLED fields use visible N/A vectors. Globally disabled or
        # ablated fields are blocked completely, including their missingness.
        padding = torch.cat([torch.zeros(batch, 1, dtype=torch.bool, device=num.device),
                             (~retained)[None, :].expand(batch, -1),
                             (~enabled)[None, :].expand(batch, -1)], dim=1)
        return self.base.transformer(tokens, src_key_padding_mask=padding), mask

    def set_stage(self, stage, context=()):
        super().set_stage(stage, context)
        for i, embedding in enumerate(self.na_embeddings):
            embedding.requires_grad_(VARIABLES[i % 3] in context)

    def clear_unused_branch_gradients(self, coverage_cpu, context):
        """Prevent AdamW decay when a batch contains no rows using a branch."""
        observed = coverage_cpu > 0
        any_observed = observed.any(dim=0).tolist()
        any_missing = (~observed).any(dim=0).tolist()
        for i in range(6):
            if VARIABLES[i % 3] not in context or not any_observed[i]:
                for parameter in self.neighbor_embeddings[i].parameters():
                    parameter.grad = None
            if VARIABLES[i % 3] not in context or not any_missing[i]:
                self.na_embeddings[i].grad = None
