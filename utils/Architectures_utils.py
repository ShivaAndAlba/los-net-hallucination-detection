
import torch
import torch.nn as nn
from einops.layers.torch import Rearrange

class EquivariantLayer(nn.Module):
    def __init__(self, d_in, d_hidden):
        super().__init__()
        self.phi_self = nn.Sequential(nn.Linear(d_in, d_hidden), nn.ReLU(), nn.Linear(d_hidden, d_hidden))
        self.phi_mean = nn.Sequential(nn.Linear(d_in, d_hidden), nn.ReLU(), nn.Linear(d_hidden, d_hidden))
    def forward(self, x):
        return self.phi_self(x) + self.phi_mean(x.mean(dim=-2, keepdim=True))

class InvariantLayer(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.rho = nn.Sequential(nn.Linear(d_in, d_out), nn.ReLU(), nn.Linear(d_out, d_out))
    def forward(self, x):
        return self.rho(x.mean(dim=-2))

class DeepSets(nn.Module):
    def __init__(self, d_in, d_hidden, d_out, K=2):
        super().__init__()
        self.equivariant_layers = nn.ModuleList([EquivariantLayer(d_in if i == 0 else d_hidden, d_hidden) for i in range(K)])
        self.invariant_layer = InvariantLayer(d_hidden, d_out)
    def forward(self, x):
        for layer in self.equivariant_layers:
            x = layer(x)
        return self.invariant_layer(x)
