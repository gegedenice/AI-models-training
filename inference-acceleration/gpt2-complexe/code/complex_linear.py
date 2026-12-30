"""Couche linéaire « complexe » à coller dans 01-gpt2-lecarnet.ipynb (étape 4).

Le vecteur réel de dimension n est lu comme n/2 nombres complexes :
x = [x_re | x_im] (première moitié = partie réelle, seconde = partie imaginaire).
La matrice réelle équivalente est [[A, -B], [B, A]] : n_in*n_out/2 nombres au lieu de n_in*n_out.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ComplexLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, gauss=False):
        super().__init__()
        assert in_features % 2 == 0 and out_features % 2 == 0
        self.i2, self.o2 = in_features // 2, out_features // 2
        self.weight_re = nn.Parameter(torch.empty(self.o2, self.i2))  # A
        self.weight_im = nn.Parameter(torch.empty(self.o2, self.i2))  # B
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.gauss = gauss  # 3 produits au lieu de 4 (utile à l'inférence)
        nn.init.normal_(self.weight_re, std=0.02)
        nn.init.normal_(self.weight_im, std=0.02)

    def dense_weight(self):
        A, B = self.weight_re, self.weight_im
        return torch.cat([torch.cat([A, -B], 1), torch.cat([B, A], 1)], 0)

    def forward(self, x):
        if not self.gauss:
            # entraînement : un seul gros produit, le plus rapide sur GPU
            return F.linear(x, self.dense_weight(), self.bias)
        A, B = self.weight_re, self.weight_im
        xr, xi = x[..., :self.i2], x[..., self.i2:]
        t1 = F.linear(xr, A)
        t2 = F.linear(xi, B)
        t3 = F.linear(xr + xi, A + B)  # A+B : à précalculer une fois en inférence
        y = torch.cat([t1 - t2, t3 - t1 - t2], -1)
        return y + self.bias if self.bias is not None else y
