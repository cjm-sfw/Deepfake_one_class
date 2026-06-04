"""Loss functions for one-class AIGC detection."""

import torch
from torch import nn
from torch.nn import functional as F


def sigmoid_focal_loss(inputs, targets, alpha=0.25, gamma=2.0, reduction='mean'):
    """Sigmoid focal loss for binary classification."""
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
    p = torch.sigmoid(inputs)
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)
    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss
    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    return loss


class CenterLoss(nn.Module):
    """Center loss for metric learning: pull same-class embeddings toward their class center.

    Centers are updated via exponential moving average from batch statistics.
    """

    def __init__(self, num_classes, feat_dim, momentum=0.9):
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.momentum = momentum
        self.register_buffer('centers', torch.zeros(num_classes, feat_dim))
        self.register_buffer('center_counts', torch.zeros(num_classes))

    def forward(self, features, labels):
        """Compute center loss and update centers.

        Args:
            features: (N, D) embeddings
            labels: (N,) class indices

        Returns:
            scalar loss
        """
        unique_labels = labels.unique()
        loss = 0.0
        n = 0

        for label in unique_labels:
            mask = labels == label
            feats = features[mask]
            center = self.centers[label]

            if mask.sum() > 0:
                dist = ((feats - center) ** 2).sum(dim=1).mean()
                loss = loss + dist
                n += 1

                with torch.no_grad():
                    batch_center = feats.mean(dim=0)
                    self.centers[label] = (
                        self.momentum * self.centers[label] + (1 - self.momentum) * batch_center
                    )

        return loss / max(n, 1)


class DeepSADLoss(nn.Module):
    """Deep Semi-supervised Anomaly Detection loss.

    Real samples (label=0): minimize L2 distance to center
    Fake samples (label=1): maximize L2 distance to center (hinge loss beyond margin)

    The center is maintained via EMA from real sample embeddings.
    """

    def __init__(self, feat_dim, margin=5.0, eta=1.0, momentum=0.99):
        super().__init__()
        self.feat_dim = feat_dim
        self.margin = margin
        self.eta = eta
        self.momentum = momentum
        self.register_buffer('center', torch.zeros(feat_dim))
        self.register_buffer('initialized', torch.tensor(0.0))

    def forward(self, features, labels):
        """Compute Deep SAD loss.

        Args:
            features: (N, D) L2-normalized embeddings
            labels: (N,) binary labels (0=real, 1=fake)

        Returns:
            scalar loss
        """
        self.center = self.center.to(features.device)
        self.initialized = self.initialized.to(features.device)

        dist = ((features - self.center) ** 2).sum(dim=1)

        real_mask = labels == 0
        fake_mask = labels == 1

        real_loss = dist[real_mask].mean() if real_mask.any() else torch.tensor(0.0, device=features.device)

        if fake_mask.any():
            fake_dist = dist[fake_mask]
            fake_loss = self.eta * F.relu(self.margin - fake_dist).mean()
        else:
            fake_loss = torch.tensor(0.0, device=features.device)

        if real_mask.any() and self.training:
            with torch.no_grad():
                batch_center = features[real_mask].mean(dim=0)
                if self.initialized < 0.5:
                    self.center.copy_(batch_center)
                    self.initialized.fill_(1.0)
                else:
                    self.center.copy_(
                        self.momentum * self.center + (1 - self.momentum) * batch_center
                    )

        return real_loss + fake_loss


class ContrastiveOneClassLoss(nn.Module):
    """Contrastive one-class loss.

    For each real sample: minimize distance to all other real samples (compactness)
    For each fake sample: maximize distance to nearest real sample center (separability)

    This encourages tight clustering of real samples and separation of fake samples.
    """

    def __init__(self, temperature=0.07, momentum=0.99):
        super().__init__()
        self.temperature = temperature
        self.momentum = momentum
        self.register_buffer('center', torch.zeros(1))
        self.register_buffer('initialized', torch.tensor(0.0))

    def forward(self, features, labels):
        """Compute contrastive one-class loss.

        Args:
            features: (N, D) L2-normalized embeddings
            labels: (N,) binary labels (0=real, 1=fake)

        Returns:
            scalar loss
        """
        features = F.normalize(features, dim=1)
        real_mask = labels == 0
        fake_mask = labels == 1

        if real_mask.sum() < 2 or not fake_mask.any():
            return torch.tensor(0.0, device=features.device)

        real_feats = features[real_mask]
        fake_feats = features[fake_mask]

        real_sim = real_feats @ real_feats.T
        n_real = real_feats.shape[0]
        real_sim_pos = real_sim[~torch.eye(n_real, dtype=torch.bool, device=features.device).reshape(n_real, n_real)].reshape(n_real, n_real - 1)
        compactness_loss = -real_sim_pos.mean()  # maximize similarity among reals

        fake_sim = fake_feats @ real_feats.T
        separability_loss = fake_sim.mean()  # minimize similarity between fake and real

        return compactness_loss + separability_loss
