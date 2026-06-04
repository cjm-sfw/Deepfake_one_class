"""Configuration utilities - adapted from UMMAFormer for MVAD classification."""

import yaml


DEFAULTS = {
    # random seed for reproducibility
    "init_rand_seed": 1234567891,
    # dataset loader identifier
    "dataset_name": "mvad",
    "devices": ['cuda:0'],
    "train_split": 'train',
    "val_split": 'val',
    "model_name": "MVADClassifier",
    "dataset": {
        "feat_stride": 1,
        "num_frames": 16,
        "default_fps": None,
        "input_dim": 1024,               # video feature dim (InternVideo)
        "audio_input_dim": 768,          # audio feature dim (BEATs)
        "num_classes": 4,                # FF/FR/RF/RR
        "downsample_rate": 1,
        "max_seq_len": 64,
        "trunc_thresh": 0.5,
        "crop_ratio": None,
        "force_upsampling": False,
        # new for MVAD
        "json_file": "data/annotations/mvad_train.json",
        "val_json_file": "data/annotations/mvad_val.json",
        "feat_folder": "data/features",
        "audio_feat_folder": "data/audio_features",
        "file_prefix": None,
        "file_ext": ".npy",
    },
    "loader": {
        "batch_size": 8,
        "num_workers": 4,
    },
    # network architecture (simplified for classification)
    "model": {
        "backbone_type": 'convTransformer',
        "fpn_type": "identity",
        "backbone_arch": (2, 2, 5),
        "scale_factor": 2,
        "regression_range": [(0, 10000)],
        "n_head": 4,
        "n_mha_win_size": -1,
        "embd_kernel_size": 3,
        "embd_dim": 512,
        "embd_with_ln": True,
        "fpn_dim": 512,
        "fpn_with_ln": True,
        "fpn_start_level": 0,
        "head_dim": 512,
        "head_kernel_size": 3,
        "head_num_layers": 3,
        "head_with_ln": True,
        "max_buffer_len_factor": 6.0,
        "use_abs_pe": False,
        "use_rel_pe": False,
        "use_pooling": True,
    },
    "train_cfg": {
        "center_sample": "radius",
        "center_sample_radius": 1.5,
        "loss_weight": 1.0,
        "cls_prior_prob": 0.01,
        "init_loss_norm": 2000,
        "clip_grad_l2norm": -1,
        "head_empty_cls": [],
        "dropout": 0.1,
        "droppath": 0.1,
        "label_smoothing": 0.0,
        "loss_type": "cross_entropy",
        "focal_gamma": 2.0,
    },
    "test_cfg": {
        "pre_nms_thresh": 0.001,
        "pre_nms_topk": 5000,
        "iou_threshold": 0.1,
        "min_score": 0.01,
        "max_seg_num": 1000,
        "nms_method": 'soft',
        "nms_sigma": 0.5,
        "duration_thresh": 0.05,
        "multiclass_nms": True,
        "ext_score_file": None,
        "voting_thresh": 0.75,
    },
    # optimizer
    "opt": {
        "type": "AdamW",
        "momentum": 0.9,
        "weight_decay": 0.05,
        "learning_rate": 1e-3,
        "epochs": 10,
        "warmup": True,
        "warmup_epochs": 1,
        "schedule_type": "cosine",
        "schedule_steps": [],
        "schedule_gamma": 0.1,
    }
}


def _merge(src, dst):
    for k, v in src.items():
        if k in dst:
            if isinstance(v, dict):
                _merge(src[k], dst[k])
        else:
            dst[k] = v


def load_default_config():
    return DEFAULTS


def _update_config(config):
    """Fill in derived / cross-referenced fields."""
    ds = config["dataset"]
    config["model"]["input_dim"] = ds["input_dim"]
    config["model"]["audio_input_dim"] = ds.get("audio_input_dim", 0)
    config["model"]["num_classes"] = ds["num_classes"]
    config["model"]["max_seq_len"] = ds["max_seq_len"]
    config["model"]["train_cfg"] = config["train_cfg"]
    config["model"]["test_cfg"] = config["test_cfg"]
    return config


def load_config(config_file, defaults=DEFAULTS):
    with open(config_file, "r") as fd:
        config = yaml.load(fd, Loader=yaml.FullLoader)
    _merge(defaults, config)
    config = _update_config(config)
    return config