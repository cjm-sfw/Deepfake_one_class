"""
MVAD One-Class Dataset.

Returns separate video and audio feature tensors for independent one-class detection,
plus duration metadata for early duration encoding.

Each item returns:
    video_id       : int
    video_feats    : Tensor [1024, T]
    audio_feats    : Tensor [768, T]  (aligned to video T)
    duration_sec   : float  (audio duration in seconds, proxy for video duration)
    has_audio      : bool
    visual_label   : int (0=real, 1=fake)
    audio_label    : int (0=real, 1=fake)
    label          : int (0-3, 4-class, for evaluation)
"""

import copy
import json
import os
import random as _random

import numpy as np
import torch
from torch.utils.data import Dataset

from .data_utils import worker_init_reset_seed, trivial_batch_collator


class MVADOneClassDataset(Dataset):
    """One-class dataset returning separate video/audio features with duration."""

    def __init__(
        self,
        is_training,
        split,
        json_file=None,
        feat_folder=None,
        audio_feat_folder=None,
        input_dim=1024,
        audio_input_dim=768,
        num_classes=4,
        max_seq_len=64,
        downsample_rate=1,
        trunc_thresh=0.5,
        crop_ratio=None,
        file_prefix=None,
        file_ext=".npy",
        beats_noise_std=0.0,
        preloaded_annotations=None,
        **kwargs,
    ):
        super().__init__()
        self.is_training = is_training
        self.split = split
        self.feat_folder = feat_folder or ""
        self.audio_feat_folder = audio_feat_folder
        self.input_dim = input_dim
        self.audio_input_dim = audio_input_dim
        self.num_classes = num_classes
        self.max_seq_len = max_seq_len
        self.downsample_rate = downsample_rate
        self.trunc_thresh = trunc_thresh
        self.crop_ratio = crop_ratio
        self.file_prefix = file_prefix or ""
        self.file_ext = file_ext
        self.beats_noise_std = beats_noise_std

        if preloaded_annotations is not None:
            self.annotations = preloaded_annotations
        else:
            with open(json_file, 'r') as f:
                self.annotations = json.load(f)

        self._id_to_item = {item['video_id']: item for item in self.annotations}
        self.video_ids = sorted([item['video_id'] for item in self.annotations])

        self._labels = np.array([item['label'] for item in self.annotations])
        self._class_counts = np.bincount(self._labels, minlength=self.num_classes)

        self._check_integrity()

    def get_attributes(self):
        return {
            'num_classes': self.num_classes,
            'input_dim': self.input_dim,
            'audio_input_dim': self.audio_input_dim,
            'max_seq_len': self.max_seq_len,
            'empty_label_ids': [],
            'tiou_thresholds': [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
        }

    def get_class_weights(self):
        total = sum(self._class_counts)
        weights = total / (self.num_classes * self._class_counts.clip(min=1))
        sample_weights = np.array([weights[int(item['label'])] for item in self.annotations])
        return sample_weights

    def _check_integrity(self, sample_size=200):
        n = len(self.video_ids)
        sample_ids = _random.sample(self.video_ids, min(sample_size, n))
        missing_v, missing_a = 0, 0
        for vid in sample_ids:
            vp = self._find_feature_file(self.feat_folder, vid)
            if not os.path.exists(vp):
                missing_v += 1
            if self.audio_feat_folder:
                ap = self._find_feature_file(self.audio_feat_folder, vid)
                if not os.path.exists(ap):
                    missing_a += 1
        if missing_v > 0 or missing_a > 0:
            ext_v = f"{missing_v}/{len(sample_ids)} missing" if missing_v else "OK"
            ext_a = f"{missing_a}/{len(sample_ids)} missing" if missing_a else "OK"
            pct = max(missing_v, missing_a) / len(sample_ids) * 100
            level = "ERROR" if pct > 50 else "WARNING"
            print(f"  [{level}] {self.split} feature integrity: video={ext_v}, audio={ext_a}")
        else:
            print(f"  [OK] {self.split} features: all {len(sample_ids)} sampled files present")

    def __len__(self):
        return len(self.annotations)

    def _find_feature_file(self, base_folder, video_id):
        """Search for a feature file: current split first, then fall back to others."""
        p = os.path.join(base_folder, self.split, f"{self.file_prefix}{video_id}{self.file_ext}")
        if os.path.exists(p):
            return p
        for sub in ['train', 'val', 'test']:
            if sub == self.split:
                continue
            p = os.path.join(base_folder, sub, f"{self.file_prefix}{video_id}{self.file_ext}")
            if os.path.exists(p):
                return p
        return os.path.join(base_folder, self.split, f"{self.file_prefix}{video_id}{self.file_ext}")

    def _load_features(self, video_id):
        feat_path = self._find_feature_file(self.feat_folder, video_id)
        if os.path.exists(feat_path):
            feats = torch.from_numpy(np.load(feat_path)).float()
            if feats.ndim == 1:
                feats = feats.unsqueeze(0)
            if feats.ndim == 2 and feats.shape[1] == self.input_dim and feats.shape[0] != self.input_dim:
                feats = feats.T
            if feats.shape[0] != self.input_dim:
                if feats.shape[0] < self.input_dim:
                    pad = torch.zeros(self.input_dim - feats.shape[0], feats.shape[1])
                    feats = torch.cat([feats, pad], dim=0)
                else:
                    feats = feats[:self.input_dim, :]
            return feats
        else:
            return torch.zeros(self.input_dim, 16)

    def _load_audio_features(self, video_id):
        if not self.audio_feat_folder:
            return torch.zeros(0, 1), False, 0.0
        feat_path = self._find_feature_file(self.audio_feat_folder, video_id)
        if os.path.exists(feat_path):
            feats = torch.from_numpy(np.load(feat_path)).float()
            if feats.ndim == 1:
                feats = feats.unsqueeze(0)
            if feats.ndim == 2 and feats.shape[1] == self.audio_input_dim and feats.shape[0] != self.audio_input_dim:
                feats = feats.T
            if feats.shape[0] != self.audio_input_dim:
                if feats.shape[0] < self.audio_input_dim:
                    pad = torch.zeros(self.audio_input_dim - feats.shape[0], feats.shape[1])
                    feats = torch.cat([feats, pad], dim=0)
                else:
                    feats = feats[:self.audio_input_dim, :]
            T = feats.shape[1]
            duration_sec = T * 0.01  # BEATs frame stride ≈ 10ms
            return feats, True, duration_sec
        else:
            return torch.zeros(self.audio_input_dim, 16), False, 0.0

    def _truncate_datadict(self, data_dict):
        feat_len = data_dict['video_feats'].shape[1]
        if feat_len <= self.max_seq_len:
            if self.crop_ratio is None:
                return data_dict
            new_max = _random.randint(
                max(round(self.crop_ratio[0] * feat_len), 1),
                min(round(self.crop_ratio[1] * feat_len), feat_len),
            )
            if feat_len == new_max:
                return data_dict
        else:
            new_max = self.max_seq_len

        data_dict = copy.deepcopy(data_dict)
        st = _random.randint(0, feat_len - new_max)
        ed = st + new_max

        data_dict['video_feats'] = data_dict['video_feats'][:, st:ed].clone()
        if data_dict['audio_feats'] is not None and data_dict['audio_feats'].shape[1] > 0:
            if data_dict['audio_feats'].shape[1] > 1:
                data_dict['audio_feats'] = data_dict['audio_feats'][:, st:ed].clone()
        return data_dict

    def __getitem__(self, idx):
        item = self.annotations[idx]
        video_id = item['video_id']

        video_feats = self._load_features(video_id)
        audio_feats, has_audio, duration_sec = self._load_audio_features(video_id)

        T_v = video_feats.shape[1]

        if has_audio and audio_feats.shape[1] > 0:
            T_a = audio_feats.shape[1]
            if T_a != T_v:
                audio_feats_aligned = torch.nn.functional.interpolate(
                    audio_feats.unsqueeze(0), size=T_v, mode='linear', align_corners=False
                ).squeeze(0)
            else:
                audio_feats_aligned = audio_feats.clone()

            if self.is_training and self.beats_noise_std > 0:
                noise = torch.randn_like(audio_feats_aligned) * self.beats_noise_std
                audio_feats_aligned = audio_feats_aligned + noise
        else:
            audio_feats_aligned = torch.zeros(self.audio_input_dim, T_v)
            duration_sec = 0.0

        visual_label = int(item.get('visual_label', 0))
        audio_label = int(item.get('audio_label', 0))
        label = int(item['label'])

        data_dict = {
            'video_id': video_id,
            'video_feats': video_feats,
            'audio_feats': audio_feats_aligned if has_audio else audio_feats_aligned,
            'has_audio': has_audio,
            'duration_sec': duration_sec if has_audio else 0.0,
            'visual_label': visual_label,
            'audio_label': audio_label,
            'label': label,
        }

        if self.is_training:
            data_dict = self._truncate_datadict(data_dict)

        return data_dict


def make_dataset(dataset_name, is_training, split, **kwargs):
    if dataset_name.lower() in ('mvad', 'mvad_oneclass'):
        return MVADOneClassDataset(is_training, split, **kwargs)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def make_data_loader(dataset, is_training, rng_generator, batch_size=8, num_workers=4, **kwargs):
    loader_kwargs = {
        'batch_size': batch_size,
        'shuffle': is_training,
        'num_workers': num_workers,
        'pin_memory': True,
        'drop_last': is_training,
        'collate_fn': trivial_batch_collator,
        'worker_init_fn': worker_init_reset_seed,
        'generator': rng_generator,
    }

    use_balanced = kwargs.get('balanced_sampling', False)
    if use_balanced and is_training:
        sample_weights = dataset.get_class_weights()
        sampler = torch.utils.data.WeightedRandomSampler(
            sample_weights, len(sample_weights), generator=rng_generator
        )
        loader_kwargs['sampler'] = sampler
        loader_kwargs.pop('shuffle', None)

    loader = torch.utils.data.DataLoader(dataset, **loader_kwargs)
    return loader
