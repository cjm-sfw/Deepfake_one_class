"""
MultiCenterCosineDetector — multi-center extension of cosine metric learning.

Each modality has k trainable centers (prototypes of known real generators).
Score = max_i cos(z, c_i):  a sample is "real" if it aligns with ANY known real prototype.
Fake samples are pushed away from ALL centers.
"""

import torch
from torch import nn
from torch.nn import functional as F

from ..models import register_meta_arch, make_backbone
from ..blocks import DurationChannel


@register_meta_arch("MultiCenterCosineDetector")
class MultiCenterCosineDetector(nn.Module):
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
        self.n_video_centers = train_cfg.get('n_video_centers', 5)
        self.n_audio_centers = train_cfg.get('n_audio_centers', 3)
        self.center_weight = train_cfg.get('center_weight', 1.0)
        self.fake_center_weight = train_cfg.get('fake_center_weight', 1.0)
        self.intra_weight = train_cfg.get('intra_weight', 0.5)
        self.inter_weight = train_cfg.get('inter_weight', 1.0)
        self.intra_margin = train_cfg.get('intra_margin', 0.5)
        self.fake_margin = train_cfg.get('fake_margin', 0.2)
        self.spread_weight = train_cfg.get('spread_weight', 0.05)
        self.center_separation_weight = train_cfg.get('center_separation_weight', 0.01)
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

        self.video_centers = nn.Parameter(torch.randn(self.n_video_centers, self.projection_dim) * 0.1)
        self.audio_centers = nn.Parameter(torch.randn(self.n_audio_centers, self.projection_dim) * 0.1)

    @property
    def device(self):
        return list(set(p.device for p in self.parameters()))[0]

    def _pool_features(self, feat, mask):
        valid_len = mask.sum(dim=-1).clamp(min=1)
        return (feat * mask).sum(dim=-1) / valid_len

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
        return projector(pooled)

    def _compute_cos_max(self, z, centers_normed):
        """z: (B, D), centers_normed: (K, D) → cos_max: (B,)"""
        cos_all = z @ centers_normed.T  # (B, K)
        cos_max, _ = cos_all.max(dim=1)  # (B,)
        return cos_max, cos_all

    def _multi_center_losses(self, z, labels, centers_normed, mask=None):
        B, D = z.shape
        device = z.device

        if mask is not None:
            z = z[mask]
            labels = labels[mask]
            B = z.shape[0]

        cos_all = z @ centers_normed.T  # (B, K)
        cos_max, nearest_idx = cos_all.max(dim=1)  # (B,), (B,)

        real_mask = labels == 0
        fake_mask = labels == 1

        center_loss = torch.tensor(0.0, device=device)
        if real_mask.any():
            center_loss = (1.0 - cos_max[real_mask]).mean()

        fake_center_loss = torch.tensor(0.0, device=device)
        if fake_mask.any():
            fake_center_loss = F.relu(cos_all[fake_mask] - self.fake_margin).mean()

        intra_loss = torch.tensor(0.0, device=device)
        sim = z @ z.T  # (B, B)
        real_real = real_mask.unsqueeze(0) & real_mask.unsqueeze(1) & ~torch.eye(B, dtype=torch.bool, device=device)
        if real_real.any():
            real_real_sim = sim[real_real]
            intra_loss = F.relu(self.intra_margin - real_real_sim).mean() + (1.0 - real_real_sim).mean()

        inter_loss = torch.tensor(0.0, device=device)
        diff_class = labels.unsqueeze(0) != labels.unsqueeze(1)
        if diff_class.any():
            diff_sim = sim[diff_class]
            inter_loss = F.relu(diff_sim).mean()

        # Center separation: encourage centers to be orthogonal (cos between centers ≈ 0)
        center_sep_loss = torch.tensor(0.0, device=device)
        K = centers_normed.shape[0]
        if K > 1:
            c_sim = centers_normed @ centers_normed.T
            off_diag = c_sim - torch.eye(K, device=device)
            center_sep_loss = F.relu(off_diag).mean()

        return center_loss, fake_center_loss, intra_loss, inter_loss, center_sep_loss

    def _spread_loss(self, z_cos):
        if z_cos.numel() < 2:
            return torch.tensor(0.0, device=z_cos.device)
        var = z_cos.var(unbiased=False)
        return F.relu(0.02 - var)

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

        v_centers_n = F.normalize(self.video_centers, dim=1)  # (Kv, D)
        a_centers_n = F.normalize(self.audio_centers, dim=1)  # (Ka, D)

        v_cos_max, v_cos_all = self._compute_cos_max(v_z, v_centers_n)
        a_cos_max, a_cos_all = self._compute_cos_max(a_z, a_centers_n)

        # Inference probabilities
        v_p_real = torch.sigmoid(v_cos_max * 5.0)
        a_p_real = torch.sigmoid(a_cos_max * 5.0)
        ha = has_audio.float()
        a_p_real = a_p_real * ha + 0.5 * (1.0 - ha)

        p_vr, p_ar = v_p_real, a_p_real
        p_vf, p_af = 1.0 - p_vr, 1.0 - p_ar
        rr, ff, fr, rf = p_vr * p_ar, p_vf * p_af, p_vf * p_ar, p_vr * p_af
        total = rr + ff + fr + rf
        four_probs = torch.stack([rr / total, fr / total, rf / total, ff / total], dim=1)

        inference_results = []
        for i in range(B):
            inference_results.append({
                'video_id': video_list[i].get('video_id', i),
                'video_real_prob': p_vr[i].item(),
                'audio_real_prob': p_ar[i].item(),
                'video_cos': v_cos_max[i].item(),
                'audio_cos': a_cos_max[i].item(),
                'four_probs': four_probs[i].detach().cpu().numpy(),
            })

        # Loss
        v_label = torch.tensor([vv.get('visual_label', 0) for vv in video_list]).float().to(self.device)
        a_label = torch.tensor([vv.get('audio_label', 0) for vv in video_list]).float().to(self.device)

        v_center, v_fake_c, v_intra, v_inter, v_sep = self._multi_center_losses(v_z, v_label, v_centers_n)
        a_center, a_fake_c, a_intra, a_inter, a_sep = self._multi_center_losses(a_z, a_label, a_centers_n, mask=has_audio)

        v_spread = self._spread_loss(v_cos_max[v_label == 0]) if (v_label == 0).any() else torch.tensor(0.0, device=self.device)
        a_spread = self._spread_loss(a_cos_max[a_label == 0]) if (a_label == 0).any() and has_audio.any() else torch.tensor(0.0, device=self.device)

        v_loss = (self.center_weight * v_center + self.fake_center_weight * v_fake_c +
                  self.intra_weight * v_intra + self.inter_weight * v_inter +
                  self.spread_weight * v_spread +
                  self.center_separation_weight * v_sep)
        a_loss = (self.center_weight * a_center + self.fake_center_weight * a_fake_c +
                  self.intra_weight * a_intra + self.inter_weight * a_inter +
                  self.spread_weight * a_spread +
                  self.center_separation_weight * a_sep)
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
            'v_center_sep_loss': v_sep,
            'a_center_loss': a_center,
            'a_fake_center_loss': a_fake_c,
            'a_intra_loss': a_intra,
            'a_inter_loss': a_inter,
            'a_spread_loss': a_spread,
            'a_center_sep_loss': a_sep,
            'v_cos_mean': v_cos_max.mean(),
            'a_cos_mean': a_cos_max[has_audio].mean() if has_audio.any() else torch.tensor(0.0, device=self.device),
            'video_real_prob': v_p_real,
            'audio_real_prob': a_p_real,
            'four_probs': four_probs,
            'results': inference_results,
        }
