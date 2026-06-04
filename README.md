# One-Class AIGC Detection — IJCAI 2026 DDL-GAV Track 2

基于度量学习的单类异常检测，用于通用 AIGC 音视频伪造检测。

> 详细的实验记录、Bug 修复历程、逐 epoch 分析和改进路线图请参见 **[Plan.md](Plan.md)**。

---

## 1. 竞赛任务

| 项目 | 说明 |
|------|------|
| **赛道** | IJCAI 2026 DDL-GAV Track 2 — 通用 AIGC 音视频伪造检测 |
| **输入** | 音视频对 (`.mp4` + `.wav` 16kHz) |
| **输出** | `binary.txt` (Real/Fake 概率) + `four_class.txt` (RR/FF/FR/RF 四分类概率) |
| **评分** | `Final = 0.4 × BinaryScore + 0.6 × FourClassScore`，其中 `Score = 0.2×AUC + 0.3×ACC + 0.3×AP + 0.2×F1` |

### 分类定义

| 类别 | visual_label | audio_label | 含义 |
|:---:|:---:|:---:|------|
| RR (0) | 0 (真) | 0 (真) | 真视频 + 真音频 |
| FR (1) | 1 (假) | 0 (真) | 假视频 + 真音频 |
| RF (2) | 0 (真) | 1 (假) | 真视频 + 假音频 |
| FF (3) | 1 (假) | 1 (假) | 假视频 + 假音频 |

> 提交顺序为 `RR, FF, FR, RF`（与内部 label 顺序不同，`infer_cosine.py` 已处理映射）。

---

## 2. 数据集

### 2.1 MVAD 数据集概览

| 统计项 | 值 |
|------|----|
| 来源 | [Modelscope MVAD](https://www.modelscope.cn/datasets/MengxueBoBo/MVAD) |
| 原始格式 | 多个 `.zip` 压缩包，内含 `.mp4` + `.wav` 配对 |
| 训练集 | ~112,000 条 |
| 验证集 | ~28,000 条 (20% 随机分割) |
| 测试集 | 11,556 条 (264条缺音频) |

### 2.2 训练/验证 Generator 分布

| 类 | 训练 Generator | 占比 |
|----|---------------|:---:|
| RR | talkvid (61K) + HarmonySet (17K) | 69.6% |
| FR | Humo (5.5K) | 5.0% |
| RF | openvid + msrvtt + internvid (18.8K) | 16.8% |
| FF | jimeng + Sora2 + pika + klingO1/1_6/2_1/2_5 (9.7K) | 8.7% |

> 测试集包含未见过的 generator (Kling2.6, Kling Avarta)，是域泛化的核心挑战。

---

## 3. 数据准备 Pipeline

完整流程：**原始 zip → 解压配对 mp4/wav → 提取特征 → 训练**

### Step 1: 获取原始数据

MVAD 数据集从 Modelscope 下载，默认缓存路径：

```
/root/.cache/modelscope/hub/datasets/MengxueBoBo/MVAD/
```

### Step 2: 重建数据集 (`tools/rebuild_mvad.py`)

遍历所有 zip 包，配对视频和音频文件，解压到统一目录结构，生成标注 JSON。

```bash
python tools/rebuild_mvad.py --num-workers 8 --overwrite
```

**输出**:

```
/workspace/MAVD/train/
├── real_real/talkvid/       video_*.mp4 + audio_*.wav
├── fake_real/Humo/          ...
├── real_fake/{openvid,msrvtt,internvid}/
└── fake_fake/{jimeng,Sora2,pika,kling*}/

data/annotations/
├── mvad_train.json          (~112K 条)
└── mvad_val.json            (~28K 条)
```

**标注 JSON 条目**:

```json
{
  "video_id": 0,
  "category": "real_fake",
  "generator": "internvid",
  "label": 2,
  "visual_label": 0, "audio_label": 1,
  "video_file": "real_fake/internvid/video_internvid_239.mp4",
  "audio_file": "real_fake/internvid/audio_internvid_239_AudioX.wav",
  "audio_model": "AudioX"
}
```

### Step 3: 提取视频特征 (`tools/extract_internvideo_features_v2.py`)

使用 **InternVideo-Next Large (1.3B)**，均匀采样 16 帧，通过 PyAV 解码。

| 参数 | 值 |
|------|----|
| 模型 | `revliter/internvideo_next_large_p14_res224_f16` |
| 帧数 | 16 |
| 输出形状 | `(1024, 16)` float32 `.npy` |

```bash
# 训练集
python tools/extract_internvideo_features_v2.py \
    --annotation data/annotations/mvad_train.json \
    --video-root /workspace/MAVD/train \
    --output-dir data/features/train \
    --device cuda:0 --batch-size 64 --num-workers 8

# 验证集
python tools/extract_internvideo_features_v2.py \
    --annotation data/annotations/mvad_val.json \
    --video-root /workspace/MAVD/train \
    --output-dir data/features/val \
    --device cuda:0 --batch-size 64 --num-workers 8
```

### Step 4: 提取音频特征 (`tools/extract_audio_features_v2.py`)

使用 **BEATs iter3+ (90M)**，输入 16kHz mono WAV。

| 参数 | 值 |
|------|----|
| 模型 | BEATs iter3+ (AS2M 预训练) |
| 检查点 | `/workspace/codes/beats/ckpts/BEATs_iter3_plus_AS2M.pt` |
| 输出形状 | `(768, T)` float32 `.npy` (T ≈ 时长秒×100) |

```bash
# 训练集
python tools/extract_audio_features_v2.py \
    --annotation data/annotations/mvad_train.json \
    --audio-root /workspace/MAVD/train \
    --output-dir data/audio_features/train \
    --ckpt /workspace/codes/beats/ckpts/BEATs_iter3_plus_AS2M.pt \
    --device cuda:0 --batch-size 16 --num-workers 4

# 验证集
python tools/extract_audio_features_v2.py \
    --annotation data/annotations/mvad_val.json \
    --audio-root /workspace/MAVD/train \
    --output-dir data/audio_features/val \
    --ckpt /workspace/codes/beats/ckpts/BEATs_iter3_plus_AS2M.pt \
    --device cuda:0 --batch-size 16 --num-workers 4
```

### 提取完成后数据目录

```
data/
├── annotations/                          # 标注 JSON (纳入 git)
│   ├── mvad_train.json                  (~31 MB)
│   ├── mvad_val.json                    (~8 MB)
│   ├── mvad_test.json                   (~3 MB)
│   ├── mvad_train_logo.json
│   └── mvad_val_logo.json
├── features/                             # 视频 .npy (gitignored, ~10 GB)
│   ├── train/  (1024×16 × 112K)
│   ├── val/    (1024×16 × 28K)
│   └── test/   (1024×16 × 11.6K)
└── audio_features/                       # 音频 .npy (gitignored, ~26 GB)
    ├── train/  (768×T × 112K)
    ├── val/    (768×T × 28K)
    └── test/   (768×T × 11.6K)
```

---

## 4. 模型架构

### CosineSingleCenterDetector (v3, 当前最佳)

纯度量学习架构，无 BCE，无 MLP。每模态一个 L2 归一化的可学习中心。

```
Video(1024,T)+DurChan(1,T) → ConvTransformer → Pool → Projector(512→128) → L2-Norm → z_v
Audio(768,T)+DurChan(1,T)  → ConvTransformer → Pool → Projector(512→128) → L2-Norm → z_a

c_v, c_a ∈ R¹²⁸ (L2-normalized, trainable)
v_cos = z_v·c_v    a_cos = z_a·c_a
```

#### 损失函数

| 损失 | 公式 | 作用 |
|------|------|------|
| L_center | `mean(1 − cos(z_real, c))` | 真样本→cos=1 |
| L_fake_center | `mean(relu(cos(z_fake, c) − 0.2))` | 假样本→cos≤0.2 |
| L_intra | `relu(0.5−cos_real_real) + (1−cos_real_real)` | 真-真聚类 |
| L_inter | `mean(relu(cos_diff))` | 真-假排斥 |
| L_spread | `relu(0.02 − var(cos_real))` | 防坍塌 |

#### 推理

```
P(real) = σ(α × (cos(z, c) − β))
α, β 在验证集上网格搜索校准

P(RR) = P(v_real) × P(a_real)
P(FF) = P(v_fake) × P(a_fake)
P(FR) = P(v_fake) × P(a_real)
P(RF) = P(v_real) × P(a_fake)
```

#### 关键配置 (`configs/cosine_center.yaml`)

| 参数 | 值 | 作用 |
|------|----|------|
| `backbone_arch` | [2,2,5] | ConvTransformer 层配置 |
| `embd_dim` | 512 | 骨干嵌入维度 |
| `projection_dim` | 128 | 度量投影维度 |
| `center_weight` / `fake_center_weight` | 0.5 / 1.0 | 拉/推权重 |
| `intra_weight` / `inter_weight` | 0.5 / 1.0 | 类内/类间权重 |
| `fake_margin` | 0.2 | 假样本余弦上限 |
| `spread_weight` | 0.05 | 反坍缩正则 |
| `batch_size` | 64 | 每 GPU 批量 |
| `epochs` | 30 | 训练轮数 (cosine restarts) |
| `use_amp` | false | 不使用 AMP |

### 已归档的模型

| 模型 | 说明 |
|------|------|
| OneClassAIGCDetector (v1) | BCE + Deep SAD，EMA 中心 |
| MultiModalMultiCenterDetector (v2) | 5v/3a Mahalanobis 多中心 |
| MultiCenterCosineDetector (v2.5) | 多中心余弦变体 |

---

## 5. 使用方法

### 5.1 安装依赖

```bash
pip install -r requirements.txt
```

### 5.2 训练

```bash
# 标准训练
python train.py -c configs/cosine_center.yaml

# 指定输出目录
python train.py -c configs/cosine_center.yaml -o my_exp

# 监控
tensorboard --logdir ckpt/cosine_center_v3_soft/logs
```

### 5.3 验证集评估

```bash
python eval.py -c configs/cosine_center.yaml \
    --ckpt ckpt/cosine_center_v3_soft/model_best.pth.tar
```

### 5.4 校准 + 推理

两步流程：先在验证集校准 α/β，再对测试集推理。

```bash
# Step 1: 校准
python tools/infer_cosine.py \
    -c configs/cosine_center.yaml \
    --ckpt ckpt/cosine_center_v3_soft/epoch_005.pth.tar \
    --calibrate

# Step 2: 推理 (用校准输出的 alpha, beta)
python tools/infer_cosine.py \
    -c configs/cosine_center.yaml \
    --ckpt ckpt/cosine_center_v3_soft/epoch_005.pth.tar \
    --alpha-v 5.0 --beta-v 0.55 \
    --alpha-a 5.5 --beta-a 0.60 \
    --bin-threshold 0.45 \
    -o submissions/result
```

### 5.5 可视化

```bash
# 度量空间距离
python tools/visualize_distances.py -c configs/cosine_center.yaml \
    --ckpt ckpt/xxx/epoch_005.pth.tar --split val

# t-SNE
python tools/visualize_tsne.py -c configs/cosine_center.yaml \
    --ckpt ckpt/xxx/epoch_005.pth.tar --split val

# PCA 余弦结构
python tools/visualize_pca_cosine.py -c configs/cosine_center.yaml \
    --ckpt ckpt/xxx/epoch_005.pth.tar --split test

# Logistic 校准分析
python tools/visualize_logistic_analysis.py \
    -c configs/cosine_center.yaml --ckpt ckpt/xxx/epoch_005.pth.tar
```

---

## 6. 实验结果

### 排行榜 (测试集, 截至 2026-05-31)

| 版本 | Bin Score | 4C Score | **Final** | 说明 |
|------|:---:|:---:|:---:|------|
| **#1 (mavd_detect)** | 0.9161 | 0.7590 | **0.8218** | 榜一 |
| V2+bias=+8 (原项目) | 0.8950 | 0.6600 | **0.7540** | 联合分类 |
| **v3 logistic ep5 (本项目)** | 0.8369 | 0.6725 | **0.7383** | 度量学习 |
| v3 sigma ep13 | — | — | 0.6960 | 余弦坍缩 |

### 与榜一的差距

| 指标 | v3 ep5 | #1 | 差距 | 占比 |
|------|:---:|:---:|:---:|:---:|
| Bin ACC | 0.797 | 0.890 | -0.093 | 24% |
| 4C AP | 0.603 | 0.707 | -0.104 | 43% |
| 4C F1 | 0.566 | 0.644 | -0.078 | 20% |
| Bin AUC | 0.881 | 0.930 | -0.050 | 13% |

> 4C AP 缺口占 43% — 榜一在 FR/RF 上的排序能力远优于乘积分解。

---

## 7. 项目结构

```
Deepfake_Project_one_class/
├── train.py                            # 训练入口
├── eval.py                             # 验证集评估
├── requirements.txt                    # Python 依赖
├── Plan.md                             # 详细实验日记 & 路线图
├── README.md                           # 本文件
│
├── configs/
│   ├── cosine_center.yaml              # 当前模型配置 (v3)
│   ├── multi_center_cosine.yaml        # 多中心余弦变体
│   └── deprecated/                     # v1/v2 配置
│       ├── one_class.yaml
│       ├── one_class_logo.yaml
│       └── multi_center.yaml
│
├── libs/
│   ├── core/config.py                  # YAML 配置加载器
│   ├── datasets/
│   │   ├── mvad_oneclass_dataset.py    # One-Class 数据集
│   │   └── data_utils.py               # batch collator
│   ├── modeling/
│   │   ├── cosine_center_detector.py   # ★ 当前模型
│   │   ├── backbones.py                # ConvTransformer / Conv
│   │   ├── blocks.py                   # Conv1D, Transformer, DurationChannel
│   │   ├── neck.py                     # FPN1D
│   │   ├── losses.py                   # DeepSAD, Center, Focal
│   │   ├── models.py                   # 注册器
│   │   ├── weight_init.py
│   │   └── deprecated/                 # v1/v2 模型
│   └── utils/
│       └── train_utils.py              # 训练循环, 竞赛指标
│
├── tools/                              # Pipeline & 推理工具
│   ├── infer_cosine.py                 # ★ 主推理 + 校准 pipeline
│   ├── rebuild_mvad.py                 # [Pipeline] 从 zip 重建数据集
│   ├── extract_internvideo_features_v2.py  # [Pipeline] 视频特征提取
│   ├── extract_audio_features_v2.py    # [Pipeline] 音频特征提取
│   ├── prepare_test_set.py             # [Pipeline] 测试集准备
│   ├── make_logo_split.py              # LOGO 分割
│   ├── calibrate_binary.py             # 二分类校准
│   ├── train_logo.py                   # LOGO 训练
│   ├── logo_calibrate.py               # LOGO 跨域校准
│   ├── visualize_*.py                  # 7 个可视化脚本
│   └── deprecated/                     # v1/v2 推理脚本
│
├── data/
│   ├── annotations/                    # 标注 JSON (纳入 git)
│   ├── features/                       # 视频 .npy (gitignored)
│   └── audio_features/                 # 音频 .npy (gitignored)
│
└── docs/
    └── cosine_center_architecture.md   # 架构详解
```

---

## 8. 已知问题 & 改进方向

| 优先级 | 问题 | 方向 |
|:---:|------|------|
| P0 | 乘积分解盲拼 — FR/RF 无法用跨模态信号 | 共享 backbone + cross-attention fusion |
| P0 | BEATs 特征真假判别力不足 | 替换为 WavLM/Large 或 Whisper encoder |
| P1 | 余弦坍缩 (epoch 13+，64% 样本 cos=1.0) | 早停 epoch 5-8 + spread_loss 权重上调 |
| P2 | Binary bias 未做 sweep | 对标原项目手动调优 |
| P2 | 缺音频样本 (264条) 硬编码 P=0.5 | 视频-only 子模型处理 |

---

## 9. 与原项目对比

| | MVADClassifier V2 | CosineSingleCenterDetector |
|---|---|---|
| 检测方式 | 4-Class + Binary 联合分类 | 独立 video/audio 单类余弦检测 |
| 损失 | Focal + BCE + consistency | 纯度量学习 |
| 时长编码 | 晚期池化后注入 | 早期输入通道注入 |
| 未知 generator | softmax 过度自信 | 余弦距离判定 |
| 参数 | 27.8M | 49.3M (双 backbone) |
| 测试 Final | 0.754 | 0.738 |
| 优势 | Bin Score 高 | 4C ACC/F1 大幅领先 |
