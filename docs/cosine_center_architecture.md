# CosineSingleCenterDetector 模型架构文档

> 纯度量学习 AIGC 音视频伪造检测器。无 BCE，无 MLP 分类头。
> 单中心 + 余弦相似度 + 真样本互拉 + 假样本推离中心 + 异类排斥。

**更新于 2026-05-29**：新增 `L_fake_center`，`L_intra` 改为仅真-真对。

---

## 1. 整体数据流

```
                  ┌─────────────────────────────────┐
                  │          Video Channel           │
                  │                                  │
video_feats ──► DurationChannel(+1) ──► convTrans──► AvgPool ──► Projector ──► L2-Norm ──► z_v (128)
(1024,T)                                                       (512→512→128)             │
                                                                                          │   cos(z_v, c_v)
                                                                                          ├──────────────────► P(video real)
video_center (128, trainable) ──► L2-Norm ──► c_v ────────────────────────────────────────┘

                  ┌─────────────────────────────────┐
                  │          Audio Channel           │
                  │                                  │
audio_feats ──► DurationChannel(+1) ──► convTrans──► AvgPool ──► Projector ──► L2-Norm ──► z_a (128)
(768,T)                                                        (512→512→128)             │
                                                                                          │   cos(z_a, c_a)
                                                                                          ├──────────────────► P(audio real)
audio_center (128, trainable) ──► L2-Norm ──► c_a ────────────────────────────────────────┘

                                          P(video real) × P(audio real) ──► 4-Class Probabilities
```

---

## 2. 模块详情

### 2.1 DurationChannel

将视频时长注入为额外特征通道。

```
输入: (B, C, T), duration_sec (B,)
      duration_norm = duration_sec / 60.0 → clamp(0,1)
      dur_channel = duration_norm.view(B,1,1).expand(B, 1, T)
输出: torch.cat([x, dur_channel], dim=1)  → (B, C+1, T)
```

### 2.2 Backbone

| 参数 | Video | Audio |
|------|-------|-------|
| 类型 | convTransformer | convTransformer |
| arch | [2, 2, 5] | [2, 2, 5] |
| scale_factor | 2 | 2 |
| n_in | 1024 + 1 | 768 + 1 |
| n_embd | 512 | 512 |
| n_head | 4 | 4 |
| max_len | 64 | 64 |
| mha_win_size | -1 (global) | -1 (global) |
| embd_kernel_size | 3 | 3 |
| path_pdrop | 0.1 | 0.1 |

### 2.3 Pooling

```python
def _pool_features(feat, mask):
    valid_len = mask.sum(dim=-1).clamp(min=1)        # (B,)
    pooled = (feat * mask).sum(dim=-1) / valid_len   # (B, embd_dim)
    return pooled
```

### 2.4 Projector

```
Linear(512, 512) → LayerNorm(512) → ReLU(inplace) → Dropout(0.2) → Linear(512, 128)
```

- LayerNorm 避免 BatchNorm 零方差坍缩
- 输出未归一化的 128 维嵌入

### 2.5 Center（可训练中心）

```python
self.video_center = nn.Parameter(torch.randn(128) * 0.1)
self.audio_center = nn.Parameter(torch.randn(128) * 0.1)
```

每次 forward 做 L2 归一化: `F.normalize(self.video_center, dim=0)`

---

## 3. 损失函数

### 3.1 四个损失组件

| 损失 | 公式 | 作用对象 | 目标 |
|------|------|----------|------|
| **L_center** | `mean(1 − cos(z_real, c))` | 真样本 | 真样本在球面上向 c 靠拢 |
| **L_fake_center** | `mean(relu(cos(z_fake, c)))` | 假样本 | cos ≤ 0，即假样本必须离开中心所在半球 |
| **L_intra** | `relu(0.5 − cos) + (1 − cos)` | 真-真对 | 真样本互拉成团，cos ≥ 0.5 → 1 |
| **L_inter** | `mean(relu(cos_diff))` | 真-假对 | 真假排斥，异类 cos ≤ 0 |

### 3.2 力场图示

```
                    ∇L_inter (排斥)
   Fake • ──────────────────────────► Real •
     │                                    │
     │ ∇L_fake_center (推离中心)          │ ∇L_center (拉向中心)
     ▼                                    ▼
   Center • ◄───────────────────────── ● c
                                      ∇L_intra (互拉)
                                   Real_i • ◄──► • Real_j
```

### 3.3 设计意图

| 力 | 假样本受此力？ | 真样本受此力？ |
|----|:---:|:---:|
| `L_center`（拉向中心） | ✗ | ✓ |
| `L_fake_center`（推离中心） | **✓ 新增** | ✗ |
| `L_intra`（同类互拉） | ✗（仅真-真） | ✓ |
| `L_inter`（异类排斥） | ✓ | ✓ |

关键：`L_fake_center` 直接作用于每个假样本，push 它们到 cos ≤ 0 半球。结合 `L_inter`（真-假排斥），假样本被双重推离中心区域，无法形成中心附近的假团。

### 3.4 总损失

```python
L_video = w_center × L_center + w_fake_c × L_fake_center + w_intra × L_intra + w_inter × L_inter
L_audio = (同上)
L_total = L_video + L_audio
```

默认权重: 全部 1.0。

---

## 4. 推理

### 4.1 校准公式

```
P(real) = σ(α × (cos(z, c) − β))
```

| 参数 | 含义 | 搜索方法 |
|------|------|----------|
| α | 决策锐度 | `[0.1/σ, 10/σ]` 对数均匀 30 格 |
| β | 决策阈值 (cos值) | `[med_fake, med_real]` 线性 30 格 |

### 4.2 校准目标

```
score = 0.5 × accuracy + 0.5 × F1
```

在验证集上最大化，不参与梯度回传。

### 4.3 无音频处理

```
P(audio real) = 0.5   (中性)
```

### 4.4 4-Class 概率

```
RR = p_vr × p_ar      FR = (1−p_vr) × p_ar
RF = p_vr × (1−p_ar)  FF = (1−p_vr) × (1−p_ar)
total = RR + FR + RF + FF
P(class_i) = prob_i / total
```

---

## 5. 训练监控

每 50 batch 输出完整损失分解：

```
Batch [50/xxx] Loss: 3.21 V_Acc: 0.85 A_Acc: 0.72
  V: c=0.85 fc=0.12 intra=0.23 inter=0.54 cos_mean=0.31
  A: c=0.72 fc=0.18 intra=0.19 inter=0.48 cos_mean=0.25
```

| 指标 | 含义 | 健康范围 |
|------|------|----------|
| `Loss` | 总损失 | 1~5，持续下降 |
| `V_Acc` / `A_Acc` | 视频/音频粗略准确率 | 0.7+ |
| `c` (center) | 真样本到中心距离 | 趋近 0（cos→1） |
| `fc` (fake_center) | 假样本惩罚 | 训练初期 ~0.1，稳定趋 0（cos≤0） |
| `intra` | 真-真互拉 | 趋近 0.5（cos→1） |
| `inter` | 真-假排斥 | 趋近 0（cos≤0） |
| `cos_mean` | 平均余弦 | 初期 ~0，真→正、假→负 |

所有指标同步写入 tensorboard。

---

## 6. 训练配置

```yaml
model:
  backbone_type: convTransformer
  backbone_arch: [2, 2, 5]
  input_dim: 1024
  audio_input_dim: 768
  max_seq_len: 64
  scale_factor: 2
  n_head: 4
  embd_dim: 512
  embd_kernel_size: 3
  embd_with_ln: true
  use_abs_pe: true
  use_rel_pe: false

train_cfg:
  dropout: 0.2
  droppath: 0.1
  projection_dim: 128
  center_weight: 1.0
  fake_center_weight: 1.0
  intra_weight: 1.0
  inter_weight: 1.0
  intra_margin: 0.5
  clip_grad_l2norm: 1.0
  use_amp: false

opt:
  type: AdamW
  learning_rate: 0.001
  weight_decay: 0.05
  epochs: 30
  warmup: true
  warmup_epochs: 4
  schedule_type: cosine_restart
  restart_T_0: 10
  restart_T_mult: 2

loader:
  batch_size: 64
  num_workers: 8
```

---

## 7. 模型参数量

```
~49.2M 参数
  - video backbone: ~24M
  - audio backbone: ~24M
  - projectors: ~0.4M (2 × 512² + 512×128)
  - centers: 256 (2 × 128)
```

---

## 8. 版本对比

| 特性 | multi_center (旧) | cosine v1 | cosine v2 (当前) |
|------|-------------------|-----------|------------------|
| 中心数 | 5+3 | 1+1 | 1+1 |
| 距离 | 马氏 d² | cos | cos |
| L_fake_center | 无 | 无 | **relu(cos(z_fake,c))** |
| L_intra 作用范围 | 无 | 真+假 | **仅真-真** |
| L_inter | push fake 远离最近中心 | relu(cos_diff) | relu(cos_diff) |
| BCE/MLP | 无 | 无 | 无 |

---

## 9. 使用方式

### 训练

```bash
cd /workspace/Deepfake_Project_one_class
python train.py -c configs/cosine_center.yaml
```

### 校准

```bash
python tools/infer_cosine.py \
  -c configs/cosine_center.yaml \
  --ckpt ckpt/cosine_center_2026_05_29_XX/epoch_030.pth.tar \
  --calibrate \
  --feat-folder data/features \
  --audio-feat-folder data/audio_features
```

### 推理

```bash
python tools/infer_cosine.py \
  -c configs/cosine_center.yaml \
  --ckpt ckpt/cosine_center_2026_05_29_XX/epoch_030.pth.tar \
  --alpha-v 5.0 --beta-v 0.3 \
  --alpha-a 5.0 --beta-a 0.3 \
  --test-json data/annotations/mvad_test.json \
  --feat-folder data/features \
  --audio-feat-folder data/audio_features \
  -o submissions_cosine
```

---

## 10. 文件清单

| 文件 | 用途 |
|------|------|
| `libs/modeling/cosine_center_detector.py` | 模型定义 (v2) |
| `configs/cosine_center.yaml` | 训练配置 |
| `tools/infer_cosine.py` | 校准 + 推理脚本 |
| `libs/modeling/__init__.py` | 模型注册 |
| `libs/utils/train_utils.py` | 打印完整损失分解 |
