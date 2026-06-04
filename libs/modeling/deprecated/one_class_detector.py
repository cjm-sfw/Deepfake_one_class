"""
OneClassAIGCDetector -- Dual-channel one-class anomaly detection for AIGC audio-visual forgery.

Architecture:
  Video Feats (1024,T) + Duration Chan -> Video Backbone -> Pool -> video_z -> VideoRealness
  Audio Feats (768,T)  + Duration Chan -> Audio Backbone -> Pool -> audio_z -> AudioRealness

Duration Encoding:
  Duration is injected as an extra input channel (1, T) BEFORE the backbone,
  providing early-stage duration awareness throughout all conv/attention layers.

Inference:
  Binary: P(Real) = P(video_is_real) * P(audio_is_real)
  4-Class: product decomposition of independent video/audio realness.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..models import register_meta_arch, make_backbone
from ..losses import DeepSADLoss


class DurationChannel(nn.Module):
    """Injects duration as an extra input channel at the earliest stage.

    Duration (scalar, seconds) is normalized and broadcast to (1, T) as an extra
    feature channel. The backbone processes this alongside visual/audio features,
    learning to use duration information throughout all layers.
    """

    def __init__(self, max_duration=60.0, channel_dim=1):
        super().__init__()
        self.max_duration = max_duration
        self.channel_dim = channel_dim

    def forward(self, x, duration_sec):
        B, C, T = x.shape
        dur_norm = (duration_sec / self.max_duration).clamp(0.0, 1.0)
        dur_channel = dur_norm.view(B, 1, 1).expand(B, self.channel_dim, T)
        dur_channel = dur_channel.to(x.device, dtype=x.dtype)
        return torch.cat([x, dur_channel], dim=1)


@register_meta_arch("OneClassAIGCDetector")
class OneClassAIGCDetector(nn.Module):
    """One-Class AIGC Detector with metric learning.

    Two independent modality channels detect real vs fake for video and audio.
    Deep SAD loss ensures real embeddings cluster tightly and fake embeddings
    are pushed beyond a margin.

    Duration is injected as an extra input channel -- the earliest possible
    stage -- so the backbone learns to use it in all conv/attention layers.
    """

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

        # Compute stride divisibility requirement for backbone
        self.max_div_factor = scale_factor ** backbone_arch[2]

        # Training config
        self.train_cfg = train_cfg
        self.train_dropout = train_cfg.get('dropout', 0.2)
        self.train_droppath = train_cfg.get('droppath', 0.1)
        self.center_loss_weight = train_cfg.get('center_loss_weight', 0.1)
        self.sad_margin = train_cfg.get('sad_margin', 5.0)
        self.sad_eta = train_cfg.get('sad_eta', 1.0)
        self.center_momentum = train_cfg.get('center_momentum', 0.99)
        self.projection_dim = train_cfg.get('projection_dim', 128)
        self.entropy_weight = train_cfg.get('entropy_weight', 0.0)

        # Duration channel injection (early encoding)
        self.duration_channel = DurationChannel(max_duration=60.0, channel_dim=1)

        # Build backbone kwargs
        def _bk_kwargs(n_in):
            return {
                'n_in': n_in,
                'n_embd': embd_dim,
                'n_head': n_head,
                'n_embd_ks': embd_kernel_size,
                'max_len': max_seq_len,
                'arch': backbone_arch,
                'mha_win_size': n_mha_win_size if isinstance(n_mha_win_size, list)
                        else [n_mha_win_size] * (1 + backbone_arch[2]),
                'scale_factor': scale_factor,
                'with_ln': embd_with_ln,
                'attn_pdrop': 0.0,
                'proj_pdrop': self.train_dropout,
                'path_pdrop': self.train_droppath,
                'use_abs_pe': use_abs_pe,
                'use_rel_pe': use_rel_pe,
            }

        # Video backbone (n_in = 1024 + 1 duration channel)
        self.video_backbone = make_backbone(backbone_type, **_bk_kwargs(input_dim + 1))

        # Audio backbone (n_in = 768 + 1 duration channel)
        self.audio_backbone = make_backbone(backbone_type, **_bk_kwargs(audio_input_dim + 1))

        # Pooling
        self.video_pool = nn.AdaptiveAvgPool1d(1)
        self.audio_pool = nn.AdaptiveAvgPool1d(1)

        # Projection heads (backbone output -> metric learning space) — LayerNorm avoids batch-dependent NaN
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

        # Binary realness classifiers
        self.video_realness = nn.Sequential(
            nn.Linear(self.projection_dim, self.projection_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(self.train_dropout),
            nn.Linear(self.projection_dim // 2, 1),
        )
        self.audio_realness = nn.Sequential(
            nn.Linear(self.projection_dim, self.projection_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(self.train_dropout),
            nn.Linear(self.projection_dim // 2, 1),
        )

        # Deep SAD losses (one per modality)
        self.video_sad = DeepSADLoss(
            self.projection_dim, margin=self.sad_margin,
            eta=self.sad_eta, momentum=self.center_momentum
        )
        self.audio_sad = DeepSADLoss(
            self.projection_dim, margin=self.sad_margin,
            eta=self.sad_eta, momentum=self.center_momentum
        )

    @property
    def device(self):
        return list(set(p.device for p in self.parameters()))[0]

    def _pool_features(self, feat, mask, pool):
        masked_feat = feat * mask
        valid_len = mask.sum(dim=-1).clamp(min=1)
        pooled = masked_feat.sum(dim=-1) / valid_len
        return pooled

    def _pad_features(self, feats_list, target_len):
        """Pad feature tensors to target_len.

        Args:
            feats_list: list of Tensors (C, T_i)
            target_len: int, the desired sequence length

        Returns:
            padded: (B, C, target_len), mask: (B, 1, target_len)
        """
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

    def _run_channel(self, backbone, feats, mask, pool, duration_sec):
        """Run one modality channel: duration-injected features -> backbone -> pool."""
        feats_with_dur = self.duration_channel(feats, duration_sec)
        out_feats, out_masks = backbone(feats_with_dur, mask)
        feat = out_feats[0]
        f_mask = out_masks[0]
        return self._pool_features(feat, f_mask, pool)

    def forward(self, video_list):
        B = len(video_list)
        self.video_sad.train(self.training)
        self.audio_sad.train(self.training)

        durations = torch.tensor([v.get('duration_sec', 0.0) for v in video_list])
        has_audio = torch.tensor([v.get('has_audio', True) for v in video_list], dtype=torch.bool)
        dur_dev = durations.to(self.device)

        video_feats_list = [v['video_feats'] for v in video_list]
        audio_feats_list = [v['audio_feats'] for v in video_list]

        if self.training:
            T_v = T_a = self.max_seq_len
        else:
            T_v = max(f.shape[1] for f in video_feats_list)
            T_a = max(f.shape[1] for f in audio_feats_list)
            # Round up to stride-compatible length for backbone
            sv = self.max_div_factor
            T_v = (T_v + sv - 1) // sv * sv
            T_a = (T_a + sv - 1) // sv * sv

        # --- Video ---
        v_padded, v_mask = self._pad_features(video_feats_list, T_v)
        video_emb = self._run_channel(
            self.video_backbone, v_padded, v_mask, self.video_pool, dur_dev
        )

        # --- Audio ---
        a_padded, a_mask = self._pad_features(audio_feats_list, T_a)
        audio_emb = self._run_channel(
            self.audio_backbone, a_padded, a_mask, self.audio_pool, dur_dev
        )

        # --- Projection heads ---
        video_z = self.video_projector(video_emb)
        audio_z = self.audio_projector(audio_emb)

        # --- Realness logits ---
        video_realness_logits = self.video_realness(video_z).squeeze(-1)
        audio_realness_logits = self.audio_realness(audio_z).squeeze(-1)

        video_real_prob = torch.sigmoid(video_realness_logits)
        audio_real_prob = torch.sigmoid(audio_realness_logits)

        # No-audio: neutral audio realness (0.5)
        ha = has_audio.float().to(self.device)
        audio_real_prob = audio_real_prob * ha + 0.5 * (1.0 - ha)
        audio_realness_logits = audio_realness_logits * ha  # zero logit = 0.5 sigmoid

        # --- Derive combined probabilities (independent channel assumption) ---
        p_vr = video_real_prob
        p_ar = audio_real_prob
        p_vf = 1.0 - p_vr
        p_af = 1.0 - p_ar

        prob_rr = p_vr * p_ar
        prob_ff = p_vf * p_af
        prob_fr = p_vf * p_ar
        prob_rf = p_vr * p_af

        total = prob_rr + prob_ff + prob_fr + prob_rf
        prob_rr = prob_rr / total.clamp(min=1e-8)
        prob_ff = prob_ff / total.clamp(min=1e-8)
        prob_fr = prob_fr / total.clamp(min=1e-8)
        prob_rf = prob_rf / total.clamp(min=1e-8)

        binary_real = prob_rr
        binary_fake = prob_ff + prob_fr + prob_rf

        # 4-class probs in internal order: [RR, FR, RF, FF]
        four_probs = torch.stack([prob_rr, prob_fr, prob_rf, prob_ff], dim=1)
        four_preds = torch.argmax(four_probs, dim=1)

        # --- Results ---
        inference_results = []
        for i in range(B):
            inference_results.append({
                'video_id': video_list[i].get('video_id', i),
                'prediction': four_preds[i].item(),
                'probabilities': four_probs[i].detach().cpu().numpy(),
                'binary_real_prob': binary_real[i].item(),
                'binary_fake_prob': binary_fake[i].item(),
                'video_real_prob': p_vr[i].item(),
                'audio_real_prob': p_ar[i].item(),
            })

        # --- Loss ---
        visual_targets = torch.tensor([v.get('visual_label', 0) for v in video_list]).float().to(self.device)
        audio_targets = torch.tensor([v.get('audio_label', 0) for v in video_list]).float().to(self.device)

        video_real_targets = 1.0 - visual_targets  # P(video is real)
        audio_real_targets = 1.0 - audio_targets

        video_bce = F.binary_cross_entropy_with_logits(video_realness_logits, video_real_targets)

        audio_bce_raw = F.binary_cross_entropy_with_logits(
            audio_realness_logits, audio_real_targets, reduction='none'
        )
        n_audio = ha.sum().clamp(min=1)
        audio_bce = (audio_bce_raw * ha).sum() / n_audio

        # Deep SAD loss
        v_real_mask = visual_targets == 0
        a_real_mask = audio_targets == 0
        has_audio_any = has_audio.any()

        video_sad_loss = self.video_sad(video_z, visual_targets) if v_real_mask.any() else torch.tensor(0.0, device=self.device)
        audio_sad_loss_val = self.audio_sad(audio_z, audio_targets) if a_real_mask.any() and has_audio_any else torch.tensor(0.0, device=self.device)
        sad_loss = video_sad_loss + audio_sad_loss_val

        # Orthogonality regularizer
        if has_audio_any and v_real_mask.any() and a_real_mask.any():
            corr_loss = (F.normalize(video_z, dim=1) * F.normalize(audio_z, dim=1)).sum(dim=1).abs().mean()
        else:
            corr_loss = torch.tensor(0.0, device=self.device)

        total_loss = video_bce + audio_bce + self.center_loss_weight * sad_loss + 0.01 * corr_loss

        # Entropy regularization: penalize bimodal predictions (P→0 or P→1)
        if self.entropy_weight > 0:
            v_entropy = -(video_real_prob * torch.log(video_real_prob + 1e-8) +
                          (1 - video_real_prob) * torch.log(1 - video_real_prob + 1e-8)).mean()
            a_entropy = -(audio_real_prob * torch.log(audio_real_prob + 1e-8) +
                          (1 - audio_real_prob) * torch.log(1 - audio_real_prob + 1e-8)).mean()
            total_loss = total_loss + self.entropy_weight * (v_entropy + a_entropy)

        return {
            'final_loss': total_loss,
            'video_bce': video_bce,
            'audio_bce': audio_bce,
            'sad_loss': sad_loss,
            'video_real_prob': video_real_prob,
            'audio_real_prob': audio_real_prob,
            'four_probs': four_probs,
            'results': inference_results,
        }
