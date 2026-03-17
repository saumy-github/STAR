# -*- coding: utf-8 -*-
#
# Copyright (C) 2020 Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG),
# acting on behalf of its Max Planck Institute for Intelligent Systems and the
# Max Planck Institute for Biological Cybernetics. All rights reserved.
#
# Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG) is holder of all proprietary rights
# on this computer program. You can only use this computer program if you have closed a license agreement
# with MPG or you get the right to use the computer program from someone who is authorized to grant you that right.
# Any use of the computer program without a valid license is prohibited and liable to prosecution.
# Contact: ps-license@tuebingen.mpg.de
#
#
# If you use this code in a research publication please consider citing the following:
#
# STAR: Sparse Trained  Articulated Human Body Regressor <https://arxiv.org/pdf/2008.08535.pdf>
#
#
# Code Developed by:
# Ahmed A. A. Osman

import torch


def verts_core(J, R, parent, weights):
    """
    Compute STAR linear-blend skinning transforms.

    Args:
        J: Joint locations tensor of shape (B, 24, 3).
        R: Joint rotation matrices tensor of shape (B, 24, 3, 3).
        parent: Parent joint indices tensor of shape (23,).
        weights: Skinning weights tensor of shape (6890, 24).

    Returns:
        T: Per-vertex transforms tensor of shape (B, 6890, 4, 4).
        G: Global joint transforms tensor of shape (B, 24, 4, 4).
    """
    batch_size = J.shape[0]
    device = J.device

    J_ = J.clone()
    J_[:, 1:, :] = J[:, 1:, :] - J[:, parent, :]

    G_ = torch.cat([R, J_[:, :, :, None]], dim=-1)
    pad_row = torch.tensor([0, 0, 0, 1], dtype=torch.float32, device=device).view(1, 1, 1, 4)
    G_ = torch.cat([G_, pad_row.expand(batch_size, 24, -1, -1)], dim=2)

    G = [G_[:, 0].clone()]
    for i in range(1, 24):
        G.append(torch.matmul(G[parent[i - 1]], G_[:, i, :, :]))
    G = torch.stack(G, dim=1)

    rest = torch.cat(
        [J, torch.zeros(batch_size, 24, 1, dtype=torch.float32, device=device)],
        dim=2,
    ).view(batch_size, 24, 4, 1)
    zeros = torch.zeros(batch_size, 24, 4, 3, dtype=torch.float32, device=device)
    rest = torch.cat([zeros, rest], dim=-1)
    rest = torch.matmul(G, rest)

    G = G - rest
    T = torch.matmul(weights, G.permute(1, 0, 2, 3).contiguous().view(24, -1))
    T = T.view(6890, batch_size, 4, 4).transpose(0, 1)
    return T, G
    