"""
CosineSingleCenterDetector — pure metric-learning AIGC detector using cosine similarity.

Single center per modality. Loss combines:
  - Center pull:      L_center = mean(1 − cos(z_real, c))
  - Fake push:        L_fake_center = mean(relu(cos(z_fake, c)))       —  cos(z_fake,c) ≤ 0
  - Intra-real:       L_intra = mean(relu(0.5 − cos_real_real)) + mean(1 − cos_real_real)
  - Inter-class:      L_inter = mean(relu(cos_diff))                    —  real-fake cos ≤ 0

Target: real cos → 1, fake cos ≤ 0, reals cluster, fakes pushed away from center.
No BCE, no MLP heads.

Inference: P(real) = σ(α × (cos(z, c) − β))   ← α,β calibrated post-training
"""

import torch
from torch import nn
from torch.nn import functional as F

from .models import register_meta_arch, make_backbone
from .blocks import DurationChannel


@register_meta_arch("CosineSingleCenterDetector")
class CosineSingleCenterDetector(nn.Module):
    """Pure metric-learning detector with single cosine-similarity center per modality."""

    def __init__(
        self,
        backbone_type,
        backbone_arch,
        input_dim,
        audio_input_dim,
        max_seq_len,
        n_head,
        n_mha_win_size,
        embd_kernel_size,
        embd_dim,
        embd_with_ln,
        scale_factor,
        fpn_dim,
        fpn_start_level,
        use_abs_pe,
        use_rel_pe,
        train_cfg,
        test_cfg,
        **kwargs,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.audio_input_dim = audio_input_dim
        self.embd_dim = embd_dim
        self.max_seq_len = max_seq_len

        self.train_cfg = train_cfg
        self.train_dropout = train_cfg.get('dropout', 0.2)
        self.train_droppath = train_cfg.get('droppath', 0.1)
        self.projection_dim = train_cfg.get('projection_dim', 128)
        self.center_weight = train_cfg.get('center_weight', 0.5)
        self.fake_center_weight = train_cfg.get('fake_center_weight', 1.0)
        self.intra_weight = train_cfg.get('intra_weight', 0.5)
        self.inter_weight = train_cfg.get('inter_weight', 1.0)
        self.intra_margin = train_cfg.get('intra_margin', 0.5)
        self.fake_margin = train_cfg.get('fake_margin', 0.2)
        self.spread_weight = train_cfg.get('spread_weight', 0.05)
        self.max_div_factor = scale_factor ** backbone_arch[2]

        self.duration_channel = DurationChannel(max_duration=60.0, channel_dim=1)

        def _bk_kwargs(n_in):
            return {
                'n_in': n_in, 'n_embd': embd_dim, 'n_head': n_head,
                'n_embd_ks': embd_kernel_size, 'max_len': max_seq_len,
                'arch': backbone_arch,
                'mha_win_size': n_mha_win_size if isinstance(n_mha_win_size, list)
                    else [n_mha_win_size] * (1 + backbone_arch[2]),
                'scale_factor': scale_factor, 'with_ln': embd_with_ln,
                'attn_pdrop': 0.0, 'proj_pdrop': self.train_dropout,
                'path_pdrop': self.train_droppath,
                'use_abs_pe': use_abs_pe, 'use_rel_pe': use_rel_pe,
            }

        self.video_backbone = make_backbone(backbone_type, **_bk_kwargs(input_dim + 1))
        self.audio_backbone = make_backbone(backbone_type, **_bk_kwargs(audio_input_dim + 1))

        self.video_projector = nn.Sequential(
            nn.Linear(embd_dim, embd_dim),
            nn.LayerNorm(embd_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.train_dropout),
            nn.Linear(embd_dim, self.projection_dim),
        )
        self.audio_projector = nn.Sequential(
            nn.Linear(embd_dim, embd_dim),
            nn.LayerNorm(embd_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.train_dropout),
            nn.Linear(embd_dim, self.projection_dim),
        )

        self.video_center = nn.Parameter(torch.randn(self.projection_dim) * 0.1)
        self.audio_center = nn.Parameter(torch.randn(self.projection_dim) * 0.1)

    @property
    def device(self):
        return list(set(p.device for p in self.parameters()))[0]

    def _pool_features(self, feat, mask):
        valid_len = mask.sum(dim=-1).clamp(min=1)
        pooled = (feat * mask).sum(dim=-1) / valid_len
        return pooled

    def _pad_features(self, feats_list, target_len):
        B = len(feats_list)
        C = feats_list[0].shape[0]
        padded = torch.zeros(B, C, target_len, device=self.device)
        mask = torch.zeros(B, 1, target_len, device=self.device)
        for i, f in enumerate(feats_list):
            f_dev = f.to(self.device)
            L = min(f_dev.shape[1], target_len)
            padded[i, :, :L] = f_dev[:, :L]
            mask[i, :, :L] = 1.0
        return padded, mask

    def _run_channel(self, backbone, feats, mask, projector, duration_sec):
        feats_with_dur = self.duration_channel(feats, duration_sec)
        out_feats, out_masks = backbone(feats_with_dur, mask)
        feat = out_feats[0]
        f_mask = out_masks[0]
        pooled = self._pool_features(feat, f_mask)
        z = projector(pooled)
        return z

    def _cosine_losses(self, z, labels, center, mask=None):
        """Compute center/intra/inter/fake_center cosine-similarity losses.

        Args:
            z:          (B, D) L2-normalized embeddings
            labels:     (B,) binary (0=real, 1=fake)
            center:     (D,) L2-normalized center
            mask:       (B,) bool, optional sample mask (e.g. has_audio)

        Returns:
            center_loss, fake_center_loss, intra_loss, inter_loss (all scalars)
        """
        B, D = z.shape
        device = z.device

        if mask is not None:
            z = z[mask]
            labels = labels[mask]
            B = z.shape[0]

        z_cos = (z * center).sum(dim=1)  # (B,), cos ∈ [-1, 1]

        real_mask = labels == 0
        fake_mask = labels == 1

        # --- Center loss: pull reals toward center ---
        if real_mask.any():
            center_loss = (1.0 - z_cos[real_mask]).mean()
        else:
            center_loss = torch.tensor(0.0, device=device)

        # --- Fake-center loss: push fakes away from center (cos ≤ fake_margin) ---
        if fake_mask.any():
            fake_center_loss = F.relu(z_cos[fake_mask] - self.fake_margin).mean()
        else:
            fake_center_loss = torch.tensor(0.0, device=device)

        # --- Intra-class loss (real-real only) ---
        intra_loss = torch.tensor(0.0, device=device)
        sim = z @ z.T  # (B, B) cosine similarity matrix
        # Only consider real-real pairs (not fake-fake)
        real_real = real_mask.unsqueeze(0) & real_mask.unsqueeze(1) & ~torch.eye(B, dtype=torch.bool, device=device)
        if real_real.any():
            real_real_sim = sim[real_real]
            intra_loss = F.relu(self.intra_margin - real_real_sim).mean() + (1.0 - real_real_sim).mean()

        # --- Inter-class loss: push different-class pairs apart ---
        inter_loss = torch.tensor(0.0, device=device)
        diff_class = labels.unsqueeze(0) != labels.unsqueeze(1)
        if diff_class.any():
            diff_sim = sim[diff_class]
            inter_loss = F.relu(diff_sim).mean()

        return center_loss, fake_center_loss, intra_loss, inter_loss

    def _spread_loss(self, z_cos):
        """Penalize lack of variance among real cos values.

        Without spread reg, all real samples collapse to cos=1.0 (zero variance).
        A small penalty on −var(cos) encourages the model to use the full [0.5, 1.0] range.
        """
        if z_cos.numel() < 2:
            return torch.tensor(0.0, device=z_cos.device)
        var = z_cos.var(unbiased=False)
        return F.relu(0.02 - var)  # target: var ≥ 0.02 (std ≈ 0.14)

    def forward(self, video_list):
        B = len(video_list)
        durations = torch.tensor([v.get('duration_sec', 0.0) for v in video_list]).to(self.device)
        has_audio = torch.tensor([v.get('has_audio', True) for v in video_list], dtype=torch.bool).to(self.device)

        video_feats_list = [v['video_feats'] for v in video_list]
        audio_feats_list = [v['audio_feats'] for v in video_list]

        T_v = self.max_seq_len if self.training else max(f.shape[1] for f in video_feats_list)
        T_a = self.max_seq_len if self.training else max(f.shape[1] for f in audio_feats_list)
        if not self.training:
            sv = self.max_div_factor
            T_v = (max(T_v, sv) + sv - 1) // sv * sv
            T_a = (max(T_a, sv) + sv - 1) // sv * sv

        v_padded, v_mask = self._pad_features(video_feats_list, T_v)
        a_padded, a_mask = self._pad_features(audio_feats_list, T_a)

        v_z = self._run_channel(self.video_backbone, v_padded, v_mask, self.video_projector, durations)
        a_z = self._run_channel(self.audio_backbone, a_padded, a_mask, self.audio_projector, durations)

        v_z = F.normalize(v_z, dim=1)
        a_z = F.normalize(a_z, dim=1)

        v_c = F.normalize(self.video_center, dim=0)
        a_c = F.normalize(self.audio_center, dim=0)

        v_cos = (v_z * v_c).sum(dim=1)
        a_cos = (a_z * a_c).sum(dim=1)

        # --- Inference probability (pre-calibration, used for training monitoring) ---
        v_p_real = torch.sigmoid(v_cos * 5.0)  # cos=0→0.5, cos=0.5→0.92, cos=1→0.99
        a_p_real = torch.sigmoid(a_cos * 5.0)

        ha = has_audio.float()
        a_p_real = a_p_real * ha + 0.5 * (1.0 - ha)

        p_vr = v_p_real
        p_ar = a_p_real
        p_vf = 1.0 - p_vr
        p_af = 1.0 - p_ar
        rr, ff, fr, rf = p_vr * p_ar, p_vf * p_af, p_vf * p_ar, p_vr * p_af
        total = rr + ff + fr + rf
        four_probs = torch.stack([rr / total, fr / total, rf / total, ff / total], dim=1)

        inference_results = []
        for i in range(B):
            inference_results.append({
                'video_id': video_list[i].get('video_id', i),
                'video_real_prob': p_vr[i].item(),
                'audio_real_prob': p_ar[i].item(),
                'video_cos': v_cos[i].item(),
                'audio_cos': a_cos[i].item(),
                'four_probs': four_probs[i].detach().cpu().numpy(),
            })

        # --- Loss ---
        v_label = torch.tensor([vv.get('visual_label', 0) for vv in video_list]).float().to(self.device)
        a_label = torch.tensor([vv.get('audio_label', 0) for vv in video_list]).float().to(self.device)

        v_center, v_fake_c, v_intra, v_inter = self._cosine_losses(v_z, v_label, v_c)
        a_center, a_fake_c, a_intra, a_inter = self._cosine_losses(a_z, a_label, a_c, mask=has_audio)

        # Spread regularization: penalize zero-variance collapse of real cos values
        v_spread = self._spread_loss(v_cos[v_label == 0]) if (v_label == 0).any() else torch.tensor(0.0, device=self.device)
        a_spread = self._spread_loss(a_cos[a_label == 0]) if (a_label == 0).any() and has_audio.any() else torch.tensor(0.0, device=self.device)

        v_loss = (self.center_weight * v_center + self.fake_center_weight * v_fake_c +
                  self.intra_weight * v_intra + self.inter_weight * v_inter +
                  self.spread_weight * v_spread)
        a_loss = (self.center_weight * a_center + self.fake_center_weight * a_fake_c +
                  self.intra_weight * a_intra + self.inter_weight * a_inter +
                  self.spread_weight * a_spread)
        total_loss = v_loss + a_loss

        return {
            'final_loss': total_loss,
            'video_loss': v_loss,
            'audio_loss': a_loss,
            'v_center_loss': v_center,
            'v_fake_center_loss': v_fake_c,
            'v_intra_loss': v_intra,
            'v_inter_loss': v_inter,
            'v_spread_loss': v_spread,
            'a_center_loss': a_center,
            'a_fake_center_loss': a_fake_c,
            'a_intra_loss': a_intra,
            'a_inter_loss': a_inter,
            'a_spread_loss': a_spread,
            'v_cos_mean': v_cos.mean(),
            'a_cos_mean': a_cos[has_audio].mean() if has_audio.any() else torch.tensor(0.0, device=self.device),
            'video_real_prob': v_p_real,
            'audio_real_prob': a_p_real,
            'four_probs': four_probs,
            'results': inference_results,
        }
