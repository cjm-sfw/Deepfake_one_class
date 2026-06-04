# IJCAI 2026 DDL-GAV Track 2 — 项目计划与诊断

## 1. 竞赛概览

**赛道**: IJCAI 2026 DDL-GAV Track 2 — 通用 AIGC 音视频伪造检测

**任务**: 输入音视频对 (`.mp4` + `.wav` 16kHz)，输出 `binary.txt` (Real/Fake) + `four_class.txt` (RR/FF/FR/RF)。

**评分**: `Final = 0.4 × (0.2AUC+0.3ACC+0.3AP+0.2F1)_binary + 0.6 × (same)_4class`

**核心挑战**: 测试集包含训练时未见的 generator (Kling2.6 ≈2K FF, Kling Avarta ≈1.2K FR)，域偏移导致 Binary ACC 从 val 0.999 跌至测试 0.682 (校准后恢复至 0.868)。

---

## 2. 数据集

### 2.1 训练/验证分布

| 类 | 训练 | 验证 | 占比 | 风险 |
|----|------|------|------|------|
| RR | 77,926 | 19,480 | 69.6% | talkvid 单 generator 占 61K |
| FR | 5,547 | 1,386 | 5.0% | **仅 Humo (sole FR source)** |
| RF | 18,824 | 4,705 | 16.8% | 3 generator |
| FF | 9,725 | 2,429 | 8.7% | 7 generator，4 kling 变体未见测试 |

测试集: 11,556 条，264 条缺音频 (2.3%)，0 条缺视频。估计分布: RR~30%, FR~11%, RF~20%, FF~39%。

## 3. 提交格式

**`binary.txt`**: `video_path 0_pred 1_pred` → 0=Real, 1=Fake
**`four_class.txt`**: `video_path 0_pred 1_pred 2_pred 3_pred` → 0=RR, 1=FF, 2=FR, 3=RF

**注意**: 模型内部 label 顺序为 RR=0, FR=1, RF=2, FF=3，与提交顺序不同。`infer_test.py` 通过显式变量 remap 正确。

---

## 4. 模型设计

此前在workspace/Deepfake_Project项目下已进行过相关实验，设计成了二分类和四分类任务来实现，该模型在训练集和验证集上拟合良好，各项指标接近1，但面对测试集存在未见过的数据时，效果较差，因此我希望基于目前的workspace/Deepfake_Project项目，重新思考和设计一个基于one class 分类的新架构，该架构主要用于独立判断视频是否为真、音频是否为真。主要思路希望向度量学习靠拢，将同属于真的视频特征或音频特征聚成密集的簇，假的视频或音频则尽可能远离这个簇。通过组合音频和视频的预测结果，即可实现二分类和四分类。

---

## 5. One-Class 架构 (已实现)

### 5.1 设计理念

将检测问题分解为两个独立的 one-class 异常检测器：
- **视频真实性检测器**: 输入视频特征 → 判断"视频是否真实"
- **音频真实性检测器**: 输入音频特征 → 判断"音频是否真实"

使用度量学习方法 (Deep SAD) 使真实样本特征聚集成紧密簇，伪造样本特征被推到距离边界之外。

### 5.2 模型架构: OneClassAIGCDetector

```
Video(1024,T) + DurChan(1,T) → Video ConvTransformer → Pool → video_emb(512)
                                                                 ↓
                                               VideoProjector(512→128) → video_z
                                               VideoRealness(128→1) → P(video_is_real)
                                               Deep SAD Loss ↕ video_center(128)

Audio(768,T)  + DurChan(1,T) → Audio ConvTransformer → Pool → audio_emb(512)
                                                                 ↓
                                               AudioProjector(512→128) → audio_z
                                               AudioRealness(128→1) → P(audio_is_real)
                                               Deep SAD Loss ↕ audio_center(128)
```

**结果组合** (独立通道假设):
```
P(RR) = P(v_real) × P(a_real)      Binary Real = P(RR)
P(FF) = P(v_fake) × P(a_fake)      Binary Fake = P(FF) + P(FR) + P(RF)
P(FR) = P(v_fake) × P(a_real)
P(RF) = P(v_real) × P(a_fake)
```

### 5.3 核心创新点

| 特性 | 旧架构 (V2) | 新架构 (One-Class) |
|------|------------|-------------------|
| 检测方式 | 4-Class + Binary 联合分类 | 独立视频/音频 one-class 检测 |
| 未知 generator | softmax 过度自信 | 度量空间距离判定 |
| 时长编码 | 池化后注入 (晚期) | 输入通道注入 (早期) |
| 损失函数 | Focal + BCE + consistency | BCE + Deep SAD + decorrelation |
| 参数 | 27.8M | 49.3M (双backbone) |

### 5.4 时长编码策略

Duration Channel: 时长标量归一化后作为额外输入通道 (1, T) 拼接到特征维度。
这使得 backbone 在所有卷积和注意力层都能感知时长信息。

### 5.5 度量学习: Deep SAD Loss

```
real样本: minimize ||projection(emb) - center||²    → 聚拢
fake样本: hinge(max(0, margin - ||projection(emb) - center||²)) → 推开

center 通过 EMA 从真实样本维护: center = 0.99×center + 0.01×batch_mean(real)
```

### 5.6 项目结构

```
Deepfake_Project_one_class/
├── train.py                       # 训练入口
├── eval.py                        # 验证集评估
├── configs/one_class.yaml         # One-Class 训练配置
├── tools/infer_test.py            # 测试集推理 → 提交
├── libs/
│   ├── datasets/mvad_oneclass_dataset.py  # 数据集 (独立视频/音频特征 + 时长)
│   ├── modeling/one_class_detector.py     # 核心模型
│   ├── modeling/losses.py                 # Deep SAD, Center, Contrastive 损失
│   ├── modeling/backbones.py              # ConvTransformer (duration channel 兼容)
│   ├── modeling/blocks.py, necks.py       # 复用基础设施
│   └── utils/train_utils.py              # 训练循环 + 竞赛指标
└── data/ → Deepfake_Project/data/        # 符号链接共享数据
```

### 5.7 使用方式

```bash
# 训练
python train.py --config configs/one_class.yaml

# 验证集评估
python eval.py --config configs/one_class.yaml \
    --ckpt ckpt/one_class_xxx/model_best.pth.tar

# 测试集推理 → 提交
python tools/infer_test.py --config configs/one_class.yaml \
    --ckpt ckpt/one_class_xxx/model_best.pth.tar -o submissions_oneclass/

# TTA 集成推理
python tools/infer_test.py --config configs/one_class.yaml \
    --ckpt ckpt/one_class_xxx/model_best.pth.tar \
    --tta-passes 5 -o submissions_oneclass_tta/
```

### 5.8 关键配置参数

| 参数 | 值 | 说明 |
|------|---|------|
| `backbone_arch` | [2,2,5] | ConvTransformer 层配置 |
| `embd_dim` | 512 | 骨干网络嵌入维度 |
| `projection_dim` | 128 | 度量学习投影空间维数 |
| `sad_margin` | 5.0 | Deep SAD 的假样本推出边界 |
| `sad_eta` | 1.0 | 假样本推开权重 |
| `center_momentum` | 0.99 | 真实中心 EMA 动量 |
| `center_loss_weight` | 0.1 | SAD loss 在总 loss 中的权重 |
| `max_seq_len` | 64 | 训练时序列长度 |
| `dropout` / `droppath` | 0.2 / 0.1 | 正则化 |
| `batch_size` | 64 | 每个 GPU batch 大小 |
| `epochs` | 20 | 训练轮数 (cosine restarts) |

### 5.9 待验证方向

1. **双通道独立检测**: 验证视频/音频独立判断 vs 联合判断的差异
2. **度量空间可视化**: t-SNE/UMAP 观察真实样本簇和伪造样本分布
3. **LOGO 域泛化**: 在留一 generator 设置下评估，与 V2 对比
4. **Deep SAD 超参数调优**: margin, η, momentum 的调参
5. **时长编码消融**: 移除 Duration Channel 的影响测量

### 5.10 实验记录: Epoch 3 距离分析 (2026-05-28)

**训练**: `configs/one_class.yaml`, 3 epochs, best_final=0.993 (val)

**检查点**: `ckpt/one_class_2026_05_28_16_32_38/model_best.pth.tar`

#### 验证集距离分布 (4000 样本)

Video Distance (距视频真实中心):
| 类别 | n | mean | median | 解释 |
|------|---|------|--------|------|
| FR (video=fake) | 1,386 | 589.0 | 523.8 | 假视频推得很远 ✓ |
| RF (video=real) | 185 | 0.00 | 0.00 | 真视频聚在中心 ✓ |
| FF (video=fake) | 2,429 | 182.8 | 124.6 | 假视频推开但比FR近 |

Audio Distance (距音频真实中心):
| 类别 | n | mean | median | 解释 |
|------|---|------|--------|------|
| FR (audio=real) | 1,386 | 0.01 | 0.00 | 真音频聚在中心 ✓ |
| RF (audio=fake) | 185 | 256.9 | 159.6 | 假音频推开 ✓ |
| FF (audio=fake) | 2,429 | 171.7 | 124.4 | 假音频推开 |

分离比: Video(91,255x) / Audio(20,364x) — 极强，但疑似过拟合。

#### 测试集预测分布 (2000 样本)

P(video is real):
```
~1.0 (>0.95):  1334 (66.7%)  ← 多数测试视频被判「真」
~0.0 (<0.05):   556 (27.8%)  ← 少数确认「假」
不确定(0.3-0.7):  35 (1.8%)  ← 几乎无灰度 → 过拟合标志
```

P(audio is real):
```
~1.0:           681 (34.1%)
~0.0:          1133 (56.6%)  ← 音频端过于敏感
不确定:           86 (4.3%)
```

推导四分类 vs 预期:
| | 预测 | 预期 | 偏差 | 诊断 |
|------|------|------|------|------|
| RR | 32.5% | ~30% | +2.5% | 基本准确 |
| FF | 25.0% | ~39% | -14% | 欠预测,被拆到RF |
| FR | 6.2% | ~11% | -5% | 欠预测 |
| RF | 36.3% | ~20% | +16% | **严重过高** |

#### 核心诊断

1. **视频端二值化过拟合**: P(v_real) 几乎只有 0 或 1，Deep SAD margin 太硬
2. **音频端过敏感**: 56.6% 测试音频判假 → 训练集假音频类型不够 (仅 3 种 audio model)
3. **FF→RF 错误**: 模型将很多全假样本拆成"视频真+音频假"，因为对 unseen video generator 的视频特征距离不够远

#### 改进方向

1. **软化 margin**: 降低 `sad_margin` (5.0→2.0)，增加不确定性区域
2. **正则化中心紧凑度**: 加入 entropy regularization 抑制二值化
3. **LOGO 训练检验**: 留一 generator 测真实域泛化 gap
4. **音频增强**: 增加更多 audio augmentation 或 mixup 来覆盖 unseen audio model

---

## 6. LOGO 训练计划 (2026-05-28)

### 6.1 动机

原有 train/val 随机分共享所有 generator → val 指标虚高 (Final=0.993)。
Epoch 3 测试集分析显示模型存在严重二值化过拟合和 RF 偏差。
需要 Leave-One-Generator-Out 分割来获得真实的域泛化指标。

### 6.2 LOGO 数据分割

| 类 | 训练 gen | 验证 gen (未见过) |
|----|---------|------------------|
| RR | talkvid (76.7K) | **HarmonySet** (20.7K) |
| FR | Humo 80% (5.5K) | Humo 20% (1.4K) ⚠️ 仅此一个gen |
| RF | openvid + msrvtt (17.0K) | **internvid** (6.5K) |
| FF | jimeng + Sora2 + pika (6.4K) | **klingO1 + kling2_1 + kling1_6 + kling2_5** (5.7K) |
| 合计 | 105,631 | 34,391 |

FR 无法 LOGO (只有 1 个 gen)，改为随机 80/20。
FF 留出了全部 kling 变体 → 直接检验对测试集 Kling2.6/Kling Avarta 的泛化。

### 6.3 配置调整

**最终方案**：LOGO 配置与原始 `configs/one_class.yaml` 完全一致，仅替换了数据路径。
所有超参数（margin、dropout、entropy 等）保持原值不变。训练稳定性已通过 3 epoch 全量测试验证。

| 参数 | 值 | 变更 |
|------|-----|------|
| `json_file` | `data/annotations/mvad_train_logo.json` | ← 仅此项不同 |
| `val_json_file` | `data/annotations/mvad_val_logo.json` | ← 仅此项不同 |
| 其余所有参数 | 同 `one_class.yaml` | 未改动 |

### 6.4 配置文件

- 数据: `data/annotations/mvad_train_logo.json` / `mvad_val_logo.json`
- 配置: `configs/one_class_logo.yaml`

```bash
# 生成 LOGO 分割
python tools/make_logo_split.py

# LOGO 训练
python train.py --config configs/one_class_logo.yaml

# 评估 (LOGO val = 域泛化指标)
python eval.py --config configs/one_class_logo.yaml \
    --ckpt ckpt/one_class_logo_xxx/model_best.pth.tar

# 测试集推理
python tools/infer_test.py --config configs/one_class_logo.yaml \
    --ckpt ckpt/one_class_logo_xxx/model_best.pth.tar -o submissions_logo/

# 度量空间可视化
python tools/visualize_distances.py --config configs/one_class_logo.yaml \
    --ckpt ckpt/one_class_logo_xxx/model_best.pth.tar \
    --split val --output-dir visualizations_logo_val
```

### 6.5 成功标准

| 指标 | 目标 |
|------|------|
| LOGO Val Final | > 0.70 (域泛化) |
| RF pred ratio | 接近 ~20% (当前 36%) |
| P(v_real) 不确定区间 (0.3-0.7) | > 5% (当前 1.8%) |
| 测试集 Final | > 0.75 (超过 V2 的 0.754) |

### 6.6 实现过程中修复的 Bug

**Bug 1 — video_id 重写** (`tools/make_logo_split.py`)
- 初版错误地重新分配了 video_id（从 0 开始连续编号），导致所有 ID 与特征文件名不匹配
- 修复：保留原始 video_id，不做重写

**Bug 2 — 跨目录特征查找** (`libs/datasets/mvad_oneclass_dataset.py`)
- LOGO 数据集从原始 train + val 合并后重新分割，训练集中 12,666 个样本来自原始 val，其特征在 `data/features/val/` 下
- 原数据集仅查找 `{split}/` 单目录，导致 12% 训练样本返回零特征 → BatchNorm 方差坍缩 → NaN loss
- 修复：`_find_feature_file()` 遍历 `['train', 'val', 'test']` 三个子目录
- 安全性：video_id 全局唯一，不会交叉读取

**Bug 3 — `_pool_features` FP16 溢出** (`libs/modeling/one_class_detector.py`)
- 原实现 `AdaptiveAvgPool1d` → `× (T / valid_len)` 在 AMP FP16 下对大值乘放大因子时可能溢出
- 修复：改为 `masked.sum(-1) / valid_len` 直接计算有效均值
- 影响较低（Bug 2 才是根因），但消除了潜在不稳定性

**Bug 4 — BatchNorm1d 方差坍缩** (`libs/modeling/one_class_detector.py`)
- Projector 使用 BatchNorm1d，在类别极度不均衡的 batch 中方差接近 0 → 除零
- 修复：改为 LayerNorm（不依赖 batch 统计量）

---

## 7. LOGO 训练结果与诊断 (2026-05-29)

### 7.1 训练结果

**配置**: `configs/one_class_logo.yaml`（与原始一致，仅换数据路径）
**检查点**: `ckpt/one_class_logo_logo/model_best.pth.tar` (epoch 5)
**Best Final**: **0.592** (域泛化指标)

### 7.2 距离标定分析 (7387 均衡样本)

| 通道 | 真实距离中位 | 伪造距离中位 | 分离倍率 | 诊断 |
|------|------------|------------|---------|------|
| 视频 | 7.6 | 37.9 | 5x | ✓ 正常 |
| 音频 | 2.2 | 0.5 | **反向** | ✗ 音频中心朝向假样本 |
| 二分类 | Final=0.859 | | | ✓ 还可 |
| 四分类 | Final=0.393 | | | ✗ 被音频拖垮 |
| 综合 | Final=0.579 | | | ≈ learned MLP (0.592) |

### 7.3 音频端崩溃根因分析

**问题**: 校准显示真实音频距离(2.2) > 伪造音频距离(0.5)，即中心被推向假音频方向。

**排查结果**:

1. **WAV 格式**: 全部一致 — 16kHz mono 16-bit PCM，无格式差异
2. **BEATs 特征**: 真/假音频特征的 L2 norm 几乎相同（talkvid 3.0/HarmonySet 2.4/jimeng 2.3/klingO1 2.4），BEATs 在原始特征层面无法区分真伪
3. **训练数据多样性不足** — 这是根因:

| | 训练集真音频 | LOGO Val 真音频 |
|------|-----------|---------------|
| 来源 | talkvid (93%) + Humo (7%) | **HarmonySet (94%)** + Humo (6%) |
| | **仅有 2 个 generator** | HarmonySet **从未在训练中出现** |

Deep SAD 音频中心实际上学的是"talkvid 的音频"，而非"真实音频"。HarmonySet 特征分布不同，导致被推得比某些假音频还远。

4. **视频端相对好的原因**: 训练集真视频仅 talkvid (1 个 gen)，但 LOGO val 也是 HarmonySet (另 1 个 gen)。视频特征维度高 (1024 vs 768)，对分布偏移更鲁棒。

### 7.4 改进建议

| 优先级 | 方向 | 方案 |
|--------|------|------|
| P0 | 真音频多样性 | 引入更多 real audio generator，或将部分 HarmonySet 划入训练集（改用其他 RR 源做 val） |
| P1 | 音频端独立调优 | 加大音频 Deep SAD 的 `center_loss_weight`，单独训练音频 backbone |
| P2 | 距离标定推理 | 当前 calibration 与 learned MLP 持平，可尝试联合校准（温度缩放） |
| P3 | 假音频多样性 | 训练集只有 5 个假音频 gen vs val 有 5 个不同 gen — 也需增加 |

---

## 8. 多中心度量学习模型 (2026-05-29)

### 8.1 动机

LOGO 分析揭示两个关键事实:

1. **整个 MVAD 数据集只有 5 个真视频来源 + 3 个真音频来源**（无隐藏来源）
2. **epoch 11 本质是 BCE 分类器** —— `center_loss_weight=0.1` vs `bce_weight=1.0`，SAD 几乎不参与训练；推理全靠 MLP 头，距离中心不起作用

结论: 去掉 BCE/MLP，纯度量学习。把所有真实 generator 放入训练，用多个原型覆盖全部真实分布。

### 8.2 架构: MultiModalMultiCenterDetector

```
Video Backbone → Projector(512→128) → video_z
                                              → DiagVarianceCenterSet(5c,128d)
                                              → min_k Σ_j (z_j - c_{k,j})² / σ²_j

Audio Backbone → Projector(512→128) → audio_z
                                              → DiagVarianceCenterSet(3c,128d)
                                              → min_k Σ_j (z_j - c_{k,j})² / σ²_j
```

**中心配置**:

| 模态 | 中心数 | 原型来源 |
|------|--------|---------|
| Video | 5 | talkvid / HarmonySet / openvid / msrvtt / internvid |
| Audio | 3 | talkvid / HarmonySet / Humo |

**度量**: Diagonal Mahalanobis (scaled L2)

```
d²(z, C) = min_k Σ_j (z_j - C_{k,j})² / σ²_j
```

σ²_j 是 per-dim 方差参数（所有中心共享），自动学习哪些维度对真实样本容忍度高、哪些维度需要严格把关。

相比纯 L2: 高方差维度（说话人差异）容忍 → 防止误杀未见真实音频。相比 cosine: 保留量级信息 → 能区分"方向对了但太远"和"真正匹配"。

### 8.3 Loss — 纯度量学习，无 BCE

```
L_v = mean_{real video} d²_v  +  η × mean_{fake video} relu(margin − d²_v)
L_a = mean_{real audio} d²_a  +  η × mean_{fake audio} relu(margin − d²_a)
L = L_v + L_a + 0.001 × ||log_var||₁
```

| 参数 | 值 | 含义 |
|------|-----|------|
| `sad_margin` | 5.0 | 假样本推到距离 ≥5 |
| `sad_eta` | 1.0 | 假样本推开力度 |
| `var_reg` | 0.001 | 方差正则化，避免 σ² 发散 |

### 8.4 推理

```
P(video real) = σ( -α_v × (d²_v − β_v) )
P(audio real) = σ( -α_a × (d²_a − β_a) )
```

α, β 在验证集上网格搜索校准。四分类和二分类由独立乘积推导，同 §5.2。

### 8.5 文件清单

| 文件 | 用途 |
|------|------|
| `libs/modeling/multi_center_detector.py` | 新模型定义 |
| `configs/multi_center.yaml` | 训练配置 |
| `tools/infer_multicenter.py` | 标定 + 推理 |

### 8.6 使用方式

```bash
# 训练
python train.py --config configs/multi_center.yaml -o mc

# 标定
python tools/infer_multicenter.py --config configs/multi_center.yaml \
    --ckpt ckpt/multi_center_xxx/model_best.pth.tar --calibrate

# 推理
python tools/infer_multicenter.py --config configs/multi_center.yaml \
    --ckpt ckpt/multi_center_xxx/model_best.pth.tar \
    --alpha-v X --beta-v X --alpha-a X --beta-a X -o submissions_mc/
```

### 8.7 与旧模型对比

| | OneClassAIGCDetector | MultiModalMultiCenterDetector |
|------|-----|------|
| 分类方式 | MLP head (BCE 驱动) | 最近中心距离 (SAD 驱动) |
| 中心数 | 1 (被 talkvid 主导) | 5 video / 3 audio |
| 度量 | L2 (被 BCE 覆盖) | Diagonal Mahalanobis |
| 推理 | MLP(projected_z) → sigmoid | min_dist → calibrated sigmoid |
| 泛化 | 依赖 BCE 学到跨 gen 模式 | 真实样本只需靠近任意一个已知原型 |
| 对 unseen gen | MLP 黑盒判断 | 距离到最近原型超出阈值 = 假 |

---

## 9. CosineSingleCenterDetector v3 — 当前最佳模型 (2026-05-30)

### 9.1 设计哲学

**cos(z, c) = 1**: z 与真实原型完全对齐 → "一定是真的"
**cos(z, c) = 0**: z 与真实原型完全正交 → "和真原型毫无关系，确定是假的"
**cos(z, c) = -1**: z 与真实原型方向相反 → "确定是假的"

cos=0 不是软边界——它是假样本被训练达成的目标状态。单中心 c 代表"真实原型"的一个线性方向。

### 9.2 架构

```
Video(1024,T) + DurChan → ConvTransformer → Pool → Projector(512->128) → L2-Norm → z_v
Audio(768,T)  + DurChan → ConvTransformer → Pool → Projector(512->128) → L2-Norm → z_a

c_v, c_a in R128 (L2-normalized, trainable)
v_cos = z_v . c_v    a_cos = z_a . c_a
```

### 9.3 损失

L_center = mean(1 - cos(z_real, c))
L_fake_center = mean(relu(cos(z_fake, c) - 0.2))
L_intra = mean(relu(0.5 - cos_real_real)) + mean(1 - cos_real_real)
L_inter = mean(relu(cos_real_fake))
L_spread = relu(0.02 - var(cos_real))

### 9.4 训练总结

v2: 30 epochs, best epoch 14, Val Final=0.978, 测试 Final=0.690
v3: 30 epochs, best epoch 13, Val Final=0.993, 测试 Final=0.696

v3 相比 v2 的改进: 添加 fake_margin=0.2, spread_weight=0.05, 软化 center/intra 权重

### 9.5 余弦坍缩问题

Epoch 1-10: cos 连续分布 (0% 坍缩)
Epoch 11-12: 过渡期
Epoch 13+: 64% 真样本 cos 坍缩至 exact 1.0

坍缩摧毁音频通道的判别力——ep13 logistic 提交 FR 预测仅 3.7% (预期 11%)

### 9.6 sigma(5cos) 与设计矛盾

cos=0 设计为"确定假"，但 sigma(5cos) 映射 cos=0 -> P=0.5 (argmax 边界)

解决方法: P(real) = sigma(alpha x (cos - beta)) with beta approx 0.5
将 cos=0 正确映射为假区域

### 9.7 当前最佳提交

| 提交 | Final | 备注 |
|------|-------|------|
| v2 sigma(5cos) ep14 | 0.690 | baseline |
| v3 sigma(5cos) ep13 | 0.696 | 坍缩 |
| **v3 logistic ep5** | **0.7383** | **最佳** |

ep5 logistic 拆解:
  Binary:  AUC=0.8805 ACC=0.7972 AP=0.8793 F1=0.7890 Score=0.8369
  4-Class: AUC=0.8411 ACC=0.7007 AP=0.6032 F1=0.5657 Score=0.6725

### 9.8 推理 pipeline 审计 (已通过)

特征加载: test split 优先查找, 已修复跨目录 bug ✓
Padding: 准确, 测试特征 16 帧 << max_seq_len=64 ✓
cos 计算: infer vs model.forward 完全一致 (delta<1e-7) ✓
概率映射: 乘积分解, 四项恒等 1 ✓
提交格式: binary [RR, not-RR], four_class [RR, FF, FR, RF] ✓

### 9.9 已知 bug

calibrate_channel() 中 TP/TN 计算反置:
  TP = ((preds==0) & (labels==0)) 计算的是 FN 而非 TP
  导致网格搜索找到垃圾参数 (alpha=1.0, beta=1.02)

### 9.10 瓶颈判断

乘积分解不是瓶颈 (信道不确定性无损传递)
根本瓶颈:
  1. 余弦坍缩: 晚期 epoch 失去度量空间表达能力
  2. 音频通道: BEATs 特征对合成语音判别力先天不足
  3. 域泛化: 单中心无法为 FR/RF 族提供独立度量锚点

---

## 10. 测试集成绩汇总 (截至 2026-05-31)

### 10.1 完整排行榜

| 版本 | Bin AUC | Bin ACC | Bin AP | Bin F1 | Bin Score | 4C AUC | 4C ACC | 4C AP | 4C F1 | 4C Score | **Final** |
|------|:-------:|:-------:|:------:|:------:|:---------:|:------:|:------:|:-----:|:-----:|:--------:|:---------:|
| **#1 (mavd_detect)** | 0.9301 | 0.8902 | — | — | **0.9161** | — | — | 0.7067 | 0.6439 | **0.7590** | **0.8218** |
| V2+bias=+8 (原项目最佳) | 0.9050 | 0.8680 | 0.9330 | 0.8680 | **0.8950** | 0.8870 | 0.6220 | 0.6760 | 0.4700 | **0.6600** | **0.7540** |
| V2+TTA+Cal bias=+4 | — | 0.820 | — | 0.470 | — | — | — | — | — | — | **0.7430** |
| V2+4classCal bias=+4 | — | 0.820 | — | 0.458 | — | — | — | — | — | — | **0.7350** |
| V2 multi-head | — | 0.682 | — | 0.469 | — | — | — | — | — | — | **0.7090** |
| V1 single-head | — | 0.590 | — | 0.410 | — | — | — | — | — | — | **0.5890** |
| | | | | | | | | | | | |
| **v3 logistic ep5 (当前最佳)** | 0.8805 | 0.7972 | 0.8793 | 0.7890 | **0.8369** | 0.8411 | 0.7007 | 0.6032 | 0.5657 | **0.6725** | **0.7383** |
| v3 sigma(5cos) ep13 | — | — | — | — | — | — | — | — | — | — | **0.6960** |
| v2 sigma(5cos) ep14 | — | — | — | — | — | — | — | — | — | — | **0.6900** |

### 10.2 vs 原项目 V2+bias=+8 (Delta=-0.016)

| 成分 | V2 original | v3 logistic | Delta |
|------|:-----------:|:-----------:|:-----:|
| Bin AUC | 0.9050 | 0.8805 | -0.025 |
| Bin ACC | 0.8680 | 0.7972 | **-0.071** |
| Bin AP | 0.9330 | 0.8793 | -0.054 |
| Bin F1 | 0.8680 | 0.7890 | -0.079 |
| 4C AUC | 0.8870 | 0.8411 | -0.046 |
| 4C ACC | 0.6220 | 0.7007 | **+0.079** |
| 4C AP | 0.6760 | 0.6032 | -0.073 |
| 4C F1 | 0.4700 | 0.5657 | **+0.096** |

One-class 在 4C ACC (+8pp) 和 F1 (+10pp) 上大幅领先——FR 预测从 0.2% 纠正到 8.9%。
但在 Binary ACC (-7pp) 上落后——原项目手工 bias=+8 做了阈值优化，one-class 未做。

### 10.3 vs #1 Leaderboard (Delta=-0.083)

| 成分 | #1 | v3 logistic | Delta | 缺口占比 |
|------|:----:|:-----------:|:-----:|:--------:|
| Bin AUC | 0.9301 | 0.8805 | -0.050 | 13% |
| Bin ACC | 0.8902 | 0.7972 | **-0.093** | 24% |
| 4C F1 | 0.6439 | 0.5657 | -0.078 | 20% |
| 4C AP | 0.7067 | 0.6032 | **-0.104** | 43% |

4C AP 是最大缺口——#1 的假样本概率排序远优于我们，对 unseen generator 的度量空间判别力更强。

### 10.4 预测分布对比

| 类 | 预期 | V2 original | v3 logistic ep5 | 趋势 |
|----|:----:|:-----------:|:---------------:|------|
| RR | 30% | 15.8% | 35.5% | 过矫正 |
| FF | 39% | 42.5% | 26.0% | 退化 |
| FR | 11% | **0.2%** | 8.9% | 大幅提升 |
| RF | 20% | 41.5% | 29.6% | 改善仍过判 |

### 10.5 One-Class 各 epoch 预测分布 (未校准)

| 版本 | RR | FF | FR | RF | Bin R% | Margin |
|------|----|----|----|----|--------|--------|
| v3 ep1 | 29.7% | 27.4% | 5.3% | 37.7% | 29.7% | 0.391 |
| v3 ep3 | 20.0% | 34.9% | 26.5% | 18.6% | 20.0% | 0.189 |
| v3 ep5 | 37.7% | 22.4% | 11.2% | 28.7% | 37.7% | 0.102 |
| v3 ep10 | 32.8% | 23.5% | 6.0% | 37.7% | 32.8% | 0.169 |
| v3 ep13 | — | — | — | — | — | — |
| v3 logistic ep5 | 35.5% | 26.0% | 8.9% | 29.6% | 35.5% | 0.952 |
| v3 logistic ep13 | 29.4% | 27.4% | 3.7% | 39.5% | 29.4% | 0.969 |

Epoch 5 是 FR 预测最好的点 (11.2% uncal, 8.9% cal)。
Epoch 3 过度判假 (20% RR)，epoch 10+ FR 退化到 6%。
Logistic 校准大幅提升 margin (0.10 -> 0.95)，但救不了 ep13 的坍缩 (FR=3.7%)。

### 10.6 追 #1 路线图

| P | 动作 | Bin | 4C | Final-> | 说明 |
|----|------|:---:|:---:|:-------:|------|
| P0 | Binary bias sweep | +0.04 | — | 0.755 | 对标原项目手工 bias 优化 |
| P0 | 解析校准 beta=0.5 alpha=17 | +0.01 | +0.01 | 0.765 | 正确实现 cos=0->fake 设计 |
| P1 | 早停 epoch 6-8 + 重新校准 | +0.01 | +0.01 | 0.775 | 坍缩前的 sweet spot |
| P1 | 多中心架构 (5v/3a centers) | +0.01 | +0.04 | 0.800 | 结构级提升，FR/RF 独立锚点 |
| P2 | 多 epoch ensemble | +0.005 | +0.01 | 0.810 | 3-5 个检查点集成 |
| P2 | 后处理 (时长, 缺音频) | +0.005 | +0.005 | 0.815 | 低风险微调 |