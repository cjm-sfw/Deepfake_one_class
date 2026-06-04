"""
MultiModalMultiCenterDetector — pure metric-learning AIGC detector.

No MLP heads, no BCE. Only Deep SAD with multi-center and per-dim variance.

Video: K_v learnable centers + diagonal variance → scaled L2 to nearest center
Audio: K_a learnable centers + diagonal variance → scaled L2 to nearest center

Loss:
  Real:  minimize squared scaled-L2 to nearest center
  Fake:  maximize squared scaled-L2 beyond margin (hinge)

Inference:
  P(real) = σ( -α × (min_dist − β) )    ← α,β calibrated post-training
"""

import torch
from torch import nn
from torch.nn import functional as F

from ..models import register_meta_arch, make_backbone
from ..blocks import DurationChannel


class DiagVarianceCenterSet(nn.Module):
    """K learnable centers with per-dim learned variance (diagonal Mahalanobis).

    d²(z, c_k) = Σ_j (z_j - c_{k,j})² / σ²_j

    The variance σ²_j is SHARED across all centers — it captures the
    natural per-dimension spread of real samples, not per-center spread.
    """

    def __init__(self, num_centers, dim, init_centers=None):
        super().__init__()
        if init_centers is not None and len(init_centers) >= num_centers:
            self.centers = nn.Parameter(torch.tensor(init_centers[:num_centers], dtype=torch.float32))
        else:
            self.centers = nn.Parameter(torch.randn(num_centers, dim) * 0.1)
        self.log_var = nn.Parameter(torch.zeros(dim))  # log(σ²)

    def forward(self, z):
        """Compute squared scaled-L2 to nearest center.

        Args:
            z: (B, D) feature vectors

        Returns:
            min_dist: (B,)  minimum squared scaled-L2 across all centers
            all_dists: (B, K)  distances to all centers
        """
        B, D = z.shape
        K = self.centers.shape[0]
        var = torch.exp(self.log_var).clamp(min=1e-4)  # (D,)

        diff = z.unsqueeze(1) - self.centers.unsqueeze(0)  # (B, K, D)
        scaled_diff = diff / var.sqrt().unsqueeze(0).unsqueeze(0)  # (B, K, D)
        all_dists = (scaled_diff ** 2).sum(dim=-1)  # (B, K)

        min_dist, _ = all_dists.min(dim=-1)  # (B,)
        return min_dist, all_dists


@register_meta_arch("MultiModalMultiCenterDetector")
class MultiModalMultiCenterDetector(nn.Module):
    """Pure metric-learning detector. No BCE, no MLP heads."""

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
        num_video_centers=5,
        num_audio_centers=3,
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
        self.sad_margin = train_cfg.get('sad_margin', 5.0)
        self.sad_eta = train_cfg.get('sad_eta', 1.0)
        self.projection_dim = train_cfg.get('projection_dim', 128)
        self.max_div_factor = scale_factor ** backbone_arch[2]

        # Duration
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

        self.video_centers = DiagVarianceCenterSet(num_video_centers, self.projection_dim)
        self.audio_centers = DiagVarianceCenterSet(num_audio_centers, self.projection_dim)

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

        v_min_dist, v_all_dists = self.video_centers(v_z)
        a_min_dist, a_all_dists = self.audio_centers(a_z)

        # --- Inference-only: calibrated probability ---
        # These are placeholders; real α,β come from calibration script
        v_p_real = torch.exp(-v_min_dist) / (1.0 + torch.exp(-v_min_dist))
        a_p_real = torch.exp(-a_min_dist) / (1.0 + torch.exp(-a_min_dist))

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
                'v_min_dist': v_min_dist[i].item(),
                'a_min_dist': a_min_dist[i].item(),
                'four_probs': four_probs[i].detach().cpu().numpy(),
            })

        # --- Loss: pure metric learning ---
        v_label = torch.tensor([vv.get('visual_label', 0) for vv in video_list]).float().to(self.device)
        a_label = torch.tensor([vv.get('audio_label', 0) for vv in video_list]).float().to(self.device)

        v_real_mask = v_label == 0
        a_real_mask = a_label == 0
        v_fake_mask = v_label == 1
        a_fake_mask = a_label == 1

        v_loss = torch.tensor(0.0, device=self.device)
        if v_real_mask.any():
            v_loss = v_loss + v_min_dist[v_real_mask].mean()
        if v_fake_mask.any():
            v_loss = v_loss + self.sad_eta * F.relu(self.sad_margin - v_min_dist[v_fake_mask]).mean()

        a_loss = torch.tensor(0.0, device=self.device)
        if a_real_mask.any() and has_audio.any():
            a_loss = a_loss + a_min_dist[a_real_mask].mean()
        if a_fake_mask.any() and has_audio.any():
            a_loss = a_loss + self.sad_eta * F.relu(self.sad_margin - a_min_dist[a_fake_mask]).mean()

        # Variance regularization: keep log_var small (prefer uniform scaling)
        var_reg = 0.001 * (self.video_centers.log_var.abs().mean() + self.audio_centers.log_var.abs().mean())

        total_loss = v_loss + a_loss + var_reg

        return {
            'final_loss': total_loss,
            'video_loss': v_loss,
            'audio_loss': a_loss,
            'v_min_dist_mean': v_min_dist.mean(),
            'a_min_dist_mean': a_min_dist.mean() if has_audio.any() else torch.tensor(0.0, device=self.device),
            'video_real_prob': v_p_real,
            'audio_real_prob': a_p_real,
            'four_probs': four_probs,
            'results': inference_results,
        }
