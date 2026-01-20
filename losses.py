import torch
import torch.nn.functional as F


def bradley_terry_loss(score_a, score_b, label):
    # label: 1 if A preferred, 0 if B preferred
    diff = score_a - score_b
    # log-sigmoid for preferred direction
    loss = F.softplus(-diff) * label + F.softplus(diff) * (1 - label)
    return loss.mean()


def hinge_loss(score_a, score_b, label, margin=1.0):
    # y = +1 if A preferred else -1
    y = label * 2 - 1
    loss = torch.clamp(margin - y * (score_a - score_b), min=0.0)
    return loss.mean()
