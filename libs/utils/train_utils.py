"""Training utilities for One-Class AIGC detector."""

import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts, MultiStepLR
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                              roc_auc_score, average_precision_score, f1_score)


def fix_random_seed(seed, include_cuda=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if include_cuda and torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def make_optimizer(model, opt_cfg):
    opt_type = opt_cfg.get('type', 'AdamW')
    lr = opt_cfg['learning_rate']
    wd = opt_cfg.get('weight_decay', 0.0)

    if opt_type == 'AdamW':
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.999))
    elif opt_type == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_type == 'SGD':
        optimizer = torch.optim.SGD(
            model.parameters(), lr=lr,
            momentum=opt_cfg.get('momentum', 0.9), weight_decay=wd
        )
    else:
        raise ValueError(f"Unknown optimizer type: {opt_type}")
    return optimizer


def make_scheduler(optimizer, opt_cfg):
    sched_type = opt_cfg.get('schedule_type', 'cosine')
    epochs = opt_cfg.get('epochs', 30)
    warmup_epochs = opt_cfg.get('warmup_epochs', 5)
    effective_epochs = epochs - warmup_epochs

    if sched_type == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=effective_epochs, eta_min=1e-6)
    elif sched_type == 'cosine_restart':
        T_0 = opt_cfg.get('restart_T_0', effective_epochs // 2)
        T_mult = opt_cfg.get('restart_T_mult', 2)
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=T_0, T_mult=T_mult, eta_min=1e-6)
    elif sched_type == 'multistep':
        milestones = opt_cfg.get('schedule_steps', [])
        scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=opt_cfg.get('schedule_gamma', 0.1))
    elif sched_type == 'none':
        scheduler = None
    else:
        raise ValueError(f"Unknown scheduler type: {sched_type}")
    return scheduler


def save_checkpoint(state, folder, is_best, file_name='checkpoint.pth.tar'):
    os.makedirs(folder, exist_ok=True)
    filepath = os.path.join(folder, file_name)
    torch.save(state, filepath)
    if is_best:
        best_path = os.path.join(folder, 'model_best.pth.tar')
        torch.save(state, best_path)


def compute_competition_metrics(all_targets, all_probs_4class):
    """Compute IJCAI 2026 composite score.

    Final = 0.4 × BinaryScore + 0.6 × FourClassScore
    Score  = 0.2×AUC + 0.3×ACC + 0.3×AP + 0.2×F1
    """
    targets = np.array(all_targets)
    probs_4c = np.array(all_probs_4class)
    n_classes = 4

    preds_4c = np.argmax(probs_4c, axis=1)
    targets_onehot = np.eye(n_classes)[targets]

    try:
        auc_4c = roc_auc_score(targets_onehot, probs_4c, average='macro', multi_class='ovr')
    except ValueError:
        auc_4c = 0.0
    acc_4c = accuracy_score(targets, preds_4c)
    try:
        ap_4c = average_precision_score(targets_onehot, probs_4c, average='macro')
    except ValueError:
        ap_4c = 0.0
    f1_4c = f1_score(targets, preds_4c, average='macro', zero_division=0)
    score_4c = 0.2 * auc_4c + 0.3 * acc_4c + 0.3 * ap_4c + 0.2 * f1_4c

    binary_targets = (targets != 0).astype(int)
    bin_probs = 1.0 - probs_4c[:, 0]  # P(fake) from 4-class
    binary_preds_bin = (bin_probs >= 0.5).astype(int)

    try:
        auc_bin = roc_auc_score(binary_targets, bin_probs)
    except ValueError:
        auc_bin = 0.0
    acc_bin = accuracy_score(binary_targets, binary_preds_bin)
    try:
        ap_bin = average_precision_score(binary_targets, bin_probs)
    except ValueError:
        ap_bin = 0.0
    f1_bin = f1_score(binary_targets, binary_preds_bin, zero_division=0)
    score_bin = 0.2 * auc_bin + 0.3 * acc_bin + 0.3 * ap_bin + 0.2 * f1_bin

    final = 0.4 * score_bin + 0.6 * score_4c

    return {
        'auc_4c': auc_4c, 'acc_4c': acc_4c, 'ap_4c': ap_4c, 'f1_4c': f1_4c,
        'score_4c': score_4c,
        'auc_bin': auc_bin, 'acc_bin': acc_bin, 'ap_bin': ap_bin, 'f1_bin': f1_bin,
        'score_bin': score_bin,
        'final': final,
    }


def train_one_epoch(model, data_loader, optimizer, epoch, tb_writer, cfg):
    model.train()
    total_loss = 0.0
    # Accumulate individual loss components for logging
    all_v_center, all_v_fake_c, all_v_intra, all_v_inter, all_v_spread, all_v_sep = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    all_a_center, all_a_fake_c, all_a_intra, all_a_inter, all_a_spread, all_a_sep = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    all_vcos, all_acos = 0.0, 0.0
    all_v_preds, all_a_preds = [], []
    all_v_targets, all_a_targets = [], []
    num_batches = len(data_loader)
    use_amp = cfg['train_cfg'].get('use_amp', False)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    for batch_idx, video_list in enumerate(data_loader):
        optimizer.zero_grad()

        with torch.amp.autocast('cuda', enabled=use_amp):
            output = model(video_list)
            loss = output['final_loss']

        scaler.scale(loss).backward()

        if cfg['train_cfg'].get('clip_grad_l2norm', -1) > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg['train_cfg']['clip_grad_l2norm'])

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        all_v_center += output.get('v_center_loss', 0.0).item()
        all_v_fake_c += output.get('v_fake_center_loss', 0.0).item()
        all_v_intra  += output.get('v_intra_loss', 0.0).item()
        all_v_inter  += output.get('v_inter_loss', 0.0).item()
        all_a_center += output.get('a_center_loss', 0.0).item()
        all_a_fake_c += output.get('a_fake_center_loss', 0.0).item()
        all_a_intra  += output.get('a_intra_loss', 0.0).item()
        all_a_inter  += output.get('a_inter_loss', 0.0).item()
        all_v_spread += output.get('v_spread_loss', 0.0).item()
        all_a_spread += output.get('a_spread_loss', 0.0).item()
        all_v_sep += output.get('v_center_sep_loss', 0.0).item()
        all_a_sep += output.get('a_center_sep_loss', 0.0).item()
        all_vcos += output.get('v_cos_mean', 0.0).item()
        all_acos += output.get('a_cos_mean', 0.0).item()

        v_probs = output['video_real_prob'].detach().cpu()
        a_probs = output['audio_real_prob'].detach().cpu()
        v_targets_batch = [v.get('visual_label', 0) for v in video_list]
        a_targets_batch = [v.get('audio_label', 0) for v in video_list]

        v_preds_bin = (v_probs < 0.5).int().numpy()
        a_preds_bin = (a_probs < 0.5).int().numpy()

        all_v_preds.extend(v_preds_bin)
        all_a_preds.extend(a_preds_bin)
        all_v_targets.extend(v_targets_batch)
        all_a_targets.extend(a_targets_batch)

        if (batch_idx + 1) % 50 == 0 or batch_idx == 0:
            n = batch_idx + 1
            avg_loss = total_loss / n
            v_acc = accuracy_score(all_v_targets, all_v_preds) if all_v_targets else 0
            a_acc = accuracy_score(all_a_targets, all_a_preds) if all_a_targets else 0
            print(f"  Batch [{batch_idx + 1}/{num_batches}] "
                  f"Loss: {avg_loss:.4f} V_Acc: {v_acc:.4f} A_Acc: {a_acc:.4f}")
            print(f"    V: c={all_v_center/n:.3f} fc={all_v_fake_c/n:.3f} intra={all_v_intra/n:.3f} inter={all_v_inter/n:.3f} spread={all_v_spread/n:.3f} sep={all_v_sep/n:.3f} cos_mean={all_vcos/n:.3f}")
            print(f"    A: c={all_a_center/n:.3f} fc={all_a_fake_c/n:.3f} intra={all_a_intra/n:.3f} inter={all_a_inter/n:.3f} spread={all_a_spread/n:.3f} sep={all_a_sep/n:.3f} cos_mean={all_acos/n:.3f}")

    avg_loss = total_loss / num_batches
    v_acc = accuracy_score(all_v_targets, all_v_preds) if all_v_targets else 0
    a_acc = accuracy_score(all_a_targets, all_a_preds) if all_a_targets else 0

    tb_writer.add_scalar('train/loss', avg_loss, epoch)
    tb_writer.add_scalar('train/video_acc', v_acc, epoch)
    tb_writer.add_scalar('train/audio_acc', a_acc, epoch)
    tb_writer.add_scalar('train/v_center', all_v_center / num_batches, epoch)
    tb_writer.add_scalar('train/v_fake_center', all_v_fake_c / num_batches, epoch)
    tb_writer.add_scalar('train/v_intra', all_v_intra / num_batches, epoch)
    tb_writer.add_scalar('train/v_inter', all_v_inter / num_batches, epoch)
    tb_writer.add_scalar('train/a_center', all_a_center / num_batches, epoch)
    tb_writer.add_scalar('train/a_fake_center', all_a_fake_c / num_batches, epoch)
    tb_writer.add_scalar('train/a_intra', all_a_intra / num_batches, epoch)
    tb_writer.add_scalar('train/a_inter', all_a_inter / num_batches, epoch)
    tb_writer.add_scalar('train/v_cos_mean', all_vcos / num_batches, epoch)
    tb_writer.add_scalar('train/a_cos_mean', all_acos / num_batches, epoch)

    train_losses = {'loss': avg_loss, 'video_acc': v_acc, 'audio_acc': a_acc}
    return train_losses


def valid_one_epoch(model, data_loader, epoch, tb_writer, cfg):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []
    all_probs, all_v_probs, all_a_probs = [], [], []
    all_video_ids = []
    num_batches = len(data_loader)

    with torch.no_grad():
        for batch_idx, video_list in enumerate(data_loader):
            output = model(video_list)
            loss = output['final_loss']
            total_loss += loss.item()

            four_probs = output['four_probs'].cpu().numpy()
            all_probs.extend(four_probs)
            all_preds.extend(np.argmax(four_probs, axis=1).tolist())

            v_probs = output['video_real_prob'].cpu().numpy()
            a_probs = output['audio_real_prob'].cpu().numpy()
            all_v_probs.extend(v_probs.tolist() if hasattr(v_probs, 'tolist') else [v_probs])
            all_a_probs.extend(a_probs.tolist() if hasattr(a_probs, 'tolist') else [a_probs])

            if isinstance(v_probs, np.ndarray) and v_probs.ndim == 0:
                v_probs = np.array([v_probs])
                a_probs = np.array([a_probs])

            for v in video_list:
                all_targets.append(v['label'])
                all_video_ids.append(v.get('video_id', 0))

    avg_loss = total_loss / num_batches
    accuracy = accuracy_score(all_targets, all_preds) if all_targets else 0

    # CBA
    cm = confusion_matrix(all_targets, all_preds, labels=[0, 1, 2, 3])
    per_class_recall = np.zeros(4)
    for c in range(4):
        if cm[c].sum() > 0:
            per_class_recall[c] = cm[c, c] / cm[c].sum()
    cba = float(per_class_recall.mean())

    tb_writer.add_scalar('val/loss', avg_loss, epoch)
    tb_writer.add_scalar('val/accuracy', accuracy, epoch)
    tb_writer.add_scalar('val/cba', cba, epoch)
    for c, name in enumerate(['real_real', 'fake_real', 'real_fake', 'fake_fake']):
        tb_writer.add_scalar(f'val/recall_{name}', per_class_recall[c], epoch)

    comp_metrics = compute_competition_metrics(all_targets, all_probs)
    final_score = comp_metrics['final']
    tb_writer.add_scalar('val/final', final_score, epoch)
    tb_writer.add_scalar('val/score_4c', comp_metrics['score_4c'], epoch)
    tb_writer.add_scalar('val/score_bin', comp_metrics['score_bin'], epoch)

    target_names = ['RR', 'FR', 'RF', 'FF']
    existing_labels = sorted(set(all_targets))
    existing_names = [target_names[i] for i in existing_labels if i < len(target_names)]

    print(f"\n  Validation Report (epoch {epoch}):")
    print(f"  Accuracy: {accuracy:.4f}  |  CBA: {cba:.4f}  |  Final: {final_score:.4f}  |  Loss: {avg_loss:.4f}")
    print(f"  4-Class: AUC={comp_metrics['auc_4c']:.4f} ACC={comp_metrics['acc_4c']:.4f} AP={comp_metrics['ap_4c']:.4f} F1={comp_metrics['f1_4c']:.4f} Score={comp_metrics['score_4c']:.4f}")
    print(f"  Binary:  AUC={comp_metrics['auc_bin']:.4f} ACC={comp_metrics['acc_bin']:.4f} AP={comp_metrics['ap_bin']:.4f} F1={comp_metrics['f1_bin']:.4f} Score={comp_metrics['score_bin']:.4f}")
    if len(existing_labels) > 1:
        try:
            report = classification_report(all_targets, all_preds,
                                           labels=existing_labels,
                                           target_names=existing_names,
                                           zero_division=0)
            print(report)
        except Exception as e:
            print(f"  (classification_report failed: {e})")

    val_losses = {
        'loss': avg_loss, 'accuracy': accuracy, 'cba': cba, 'final': final_score,
        'score_4c': comp_metrics['score_4c'], 'score_bin': comp_metrics['score_bin'],
    }
    return val_losses
