from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from typing import Tuple
from abc import ABC

import torch
import torch.nn as nn
import torch.nn.functional as F




class PPC(nn.Module, ABC):
    def __init__(self, configer):
        super(PPC, self).__init__()

        self.configer = configer
        self.weights = torch.ones(self.configer.num_prototype*self.configer.label_num)
        self.weights[:self.configer.num_prototype] = self.configer.ppc_neg_weight
        self.weights = self.weights.to('cuda:0') if torch.cuda.is_available() else self.weights


    def forward(self, contrast_logits, contrast_target):

        for i in range(self.configer.num_prototype):
            contrast_logits = contrast_logits[contrast_target != i, :]
            contrast_target = contrast_target[contrast_target != i]

        loss_ppc = F.cross_entropy(contrast_logits, contrast_target.long())
        #loss_ppc = F.cross_entropy(contrast_logits, contrast_target.long())
        return loss_ppc




class PPD(nn.Module, ABC):
    def __init__(self, configer):
        super(PPD, self).__init__()

        self.configer = configer


    def forward(self, contrast_logits, contrast_target):
        # contrast_logits = contrast_logits[contrast_target != self.ignore_label, :]
        # contrast_target = contrast_target[contrast_target != self.ignore_label]
        # weights = torch.ones_like(contrast_target)
        # for i in range(self.configer.num_prototype):
        #     weights[contrast_target == i] = self.configer.ppd_neg_weight
        # contrast_logits = contrast_logits * weights.unsqueeze(-1)
        for i in range(self.configer.num_prototype):
            contrast_logits = contrast_logits[contrast_target != i, :]
            contrast_target = contrast_target[contrast_target != i]


        logits = torch.gather(contrast_logits, 1, contrast_target[:, None].long())
        # loss_ppd = ((1 - logits).pow(2)* weights.unsqueeze(-1)).mean()
        loss_ppd = (1 - logits).pow(2).mean()
        return loss_ppd

class PixelPrototypeCELoss(nn.Module, ABC):
    def __init__(self, configer=None):
        super(PixelPrototypeCELoss, self).__init__()

        self.configer = configer


        self.loss_ppc_weight = self.configer.protoseg.get('loss_ppc_weight')
        self.loss_ppd_weight = self.configer.protoseg.get('loss_ppd_weight')


        self.seg_criterion = nn.CrossEntropyLoss()

        # self.seg_criterion = GCLLoss([2788600, 27886, 5814, 7692, 3026, 726], m=0.1, s=20, weight=[1,1, 1, 1, 1,1], train_cls=True, noise_mul=0.5, gamma=1.0)
        self.ppc_criterion = PPC(configer=configer)
        self.ppd_criterion = PPD(configer=configer)

    def forward(self, preds, target, grid_mask2d):
        b, h, w =target.size(0), target.size(1), target.size(2)

        if isinstance(preds, dict):
            assert "seg" in preds
            assert "logits" in preds
            assert "target" in preds

            # mask_reshape = torch.tril(grid_mask2d).view(-1)
            seg = preds['seg']
            contrast_logits = preds['logits']
            contrast_target = preds['target']
            # loss_ppc = self.ppc_criterion(contrast_logits[torch.tril(grid_mask2d).view(-1)], contrast_target[torch.tril(grid_mask2d).view(-1)])
            # loss_ppd = self.ppd_criterion(contrast_logits[torch.tril(grid_mask2d).view(-1)], contrast_target[torch.tril(grid_mask2d).view(-1)])
            # loss = self.seg_criterion(seg.permute(0,2,3,1)[torch.tril(grid_mask2d)], target[torch.tril(grid_mask2d)])
            loss_ppc = self.ppc_criterion(contrast_logits, contrast_target)
            loss_ppd = self.ppd_criterion(contrast_logits, contrast_target)
            # loss = self.seg_criterion(seg, target)
            loss = self.seg_criterion(seg.permute(0, 2, 3, 1)[torch.tril(grid_mask2d)], target[torch.tril(grid_mask2d)])

            return loss + self.loss_ppc_weight * loss_ppc + self.loss_ppd_weight * loss_ppd

        seg = preds
        loss = self.seg_criterion(seg, target)
        return loss

