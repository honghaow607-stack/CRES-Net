#!/usr/bin/env python3
"""Extended evaluation and ablation script for CRES-Net:
1. Mechanism-isolating ablations (CRRC residual encoding & reference; RASC sub-components)
2. Operating-point security analysis (AUC-ROC, EER, TPR@FPR=1%/5%/10%, FPR@TPR=80%/90%)
3. Cross-language generalization (Chinese -> English, English -> Chinese)
4. Cross-method evaluation (PMS 4-dim & HPS)
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, TensorDataset

# Exact hyperparameters from GitHub CRES-Net.py
BATCH_SIZE = 256
TRAIN_EPOCHS = 100
NUM_CLASS = 2
NUM_LAYERS = 3
HIDDEN_DIM = 96
EMBEDDING_DIM = 24
TRAIN_LR = 3e-4
WEIGHT_DECAY = 3e-4
FOCAL_GAMMA = 1.0
NATIVE_WEIGHT = 0.12
ORDER_WEIGHT = 0.10
ORDER_MARGIN = 0.10
CROP_PROBABILITY = 0.50
CROP_RATIOS = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00)
VALIDATE_EVERY = 2
EARLY_STOP_PATIENCE = 10

VARIANTS = (
    "full",
    "z_only",
    "abs_r_only",
    "r_z",
    "static_ref",
    "wo_crrc",
    "wo_ordinal",
    "crop_hard_label",
    "wo_crop",
    "wo_rasc",
)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_embedding_rate(rate):
    return torch.where(rate > 1.0, rate / 100.0, rate)


class TemporalResidualBlock(nn.Module):
    def __init__(self, hidden_dim, dilation):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, hidden_dim)
        self.norm2 = nn.GroupNorm(1, hidden_dim)
        self.conv1 = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size=3, padding=dilation, dilation=dilation
        )
        self.conv2 = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size=3, padding=dilation, dilation=dilation
        )
        self.dropout = nn.Dropout(0.12)

    def forward(self, x):
        residual = x
        x = self.conv1(F.gelu(self.norm1(x)))
        x = self.dropout(x)
        x = self.conv2(F.gelu(self.norm2(x)))
        return residual + self.dropout(x)


class CRESNetAblation(nn.Module):
    FIELD_MIN = (0, 0, 0, 20, 20, -1, -1)
    FIELD_MAX = (127, 31, 31, 143, 143, 1, 1)

    def __init__(
        self,
        feature_columns=(0, 1, 2),
        variant="full",
        num_layers=NUM_LAYERS,
        hidden_dim=HIDDEN_DIM,
        embedding_dim=EMBEDDING_DIM,
        tau=0.70,
    ):
        super().__init__()
        assert variant in VARIANTS, f"Unknown variant: {variant}"
        self.feature_columns = tuple(int(i) for i in feature_columns)
        self.variant = variant
        self.tau = float(tau)
        self.field_count = len(self.feature_columns)

        field_min = torch.tensor(
            [self.FIELD_MIN[i] for i in self.feature_columns], dtype=torch.long
        )
        field_max = torch.tensor(
            [self.FIELD_MAX[i] for i in self.feature_columns], dtype=torch.long
        )
        self.register_buffer("field_min", field_min)
        self.register_buffer("field_max", field_max)

        vocab_sizes = (field_max - field_min + 1).tolist()
        self.field_embeddings = nn.ModuleList(
            nn.Embedding(int(v), embedding_dim) for v in vocab_sizes
        )
        self.field_identifiers = nn.Parameter(
            torch.empty(self.field_count, embedding_dim)
        )
        nn.init.normal_(self.field_identifiers, std=0.02)

        if variant == "static_ref":
            # Simple learned static reference per field (no context prediction)
            self.static_reference = nn.Parameter(
                torch.zeros(self.field_count, embedding_dim)
            )
            self.cover_context_predictor = None
        elif variant == "z_only":
            self.cover_context_predictor = None
        else:
            self.cover_context_predictor = nn.Sequential(
                nn.Linear(embedding_dim * 4, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(0.10),
                nn.Linear(hidden_dim, embedding_dim),
            )

        if variant == "z_only":
            # Exact same 1-layer encoder depth as full/abs_r_only/r_z (observation only, no residual)
            self.residual_encoder = nn.Sequential(
                nn.Linear(embedding_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
        elif variant == "abs_r_only":
            self.residual_encoder = nn.Sequential(
                nn.Linear(embedding_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
        elif variant == "r_z":
            self.residual_encoder = nn.Sequential(
                nn.Linear(embedding_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
        else:
            self.residual_encoder = nn.Sequential(
                nn.Linear(embedding_dim * 3, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )

        self.frame_encoder = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.10),
        )
        self.temporal_blocks = nn.ModuleList(
            TemporalResidualBlock(hidden_dim, 2 ** layer)
            for layer in range(num_layers)
        )
        self.local_evidence_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.pool_stat_dim = 7
        self.feature_head = nn.Sequential(
            nn.Linear(hidden_dim * 3 + self.pool_stat_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.18),
            nn.Linear(96, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.classifier = nn.Linear(64, NUM_CLASS)

    @staticmethod
    def _temporal_neighbors(values):
        zero = torch.zeros_like(values[:, :1])
        previous = torch.cat((zero, values[:, :-1]), dim=1)
        following = torch.cat((values[:, 1:], zero), dim=1)
        return previous, following

    @staticmethod
    def _top_fraction_mean(values, fraction):
        count = max(1, int(round(values.size(1) * fraction)))
        return values.topk(count, dim=1).values.mean(dim=1)

    def _embed_fields(self, x):
        tokens = []
        for local_id, embedding in enumerate(self.field_embeddings):
            values = x[:, :, local_id].long()
            minimum = self.field_min[local_id]
            tokens.append(embedding(values - minimum))
        return torch.stack(tokens, dim=2)

    def forward(self, x):
        token = self._embed_fields(x)  # [B, T, C, E]

        if self.variant == "z_only":
            native_error = token.new_zeros((x.size(0), x.size(1), self.field_count))
            field_feature = self.residual_encoder(token)
        else:
            if self.variant == "static_ref":
                expected_token = self.static_reference.view(
                    1, 1, self.field_count, -1
                ).expand_as(token)
            else:
                previous, following = self._temporal_neighbors(token)
                token_sum = token.sum(dim=2, keepdim=True)
                if self.field_count > 1:
                    other_current = (token_sum - token) / float(self.field_count - 1)
                else:
                    other_current = torch.zeros_like(token)
                field_id = self.field_identifiers.view(
                    1, 1, self.field_count, -1
                ).expand(x.size(0), x.size(1), -1, -1)
                context = torch.cat((previous, following, other_current, field_id), dim=-1)
                expected_token = self.cover_context_predictor(context)

            native_error = (expected_token - token.detach()).pow(2).mean(dim=-1)

            if self.variant == "wo_crrc":
                # Allow classification gradients to update predictor (paper ablation)
                expected_for_residual = expected_token
            else:
                expected_for_residual = expected_token.detach()

            residual = token - expected_for_residual
            if self.variant == "abs_r_only":
                field_feature = self.residual_encoder(residual.abs())
            elif self.variant == "r_z":
                field_feature = self.residual_encoder(torch.cat((residual, token), dim=-1))
            else:
                field_feature = self.residual_encoder(
                    torch.cat((residual, residual.abs(), token), dim=-1)
                )

        field_mean = field_feature.mean(dim=2)
        field_std = field_feature.std(dim=2, unbiased=False)
        field_max = field_feature.amax(dim=2)
        frame = self.frame_encoder(torch.cat((field_mean, field_std, field_max), dim=-1))
        temporal = frame.transpose(1, 2)
        for block in self.temporal_blocks:
            temporal = block(temporal)
        temporal = temporal.transpose(1, 2)

        local_hidden = F.gelu(field_feature + temporal.unsqueeze(2))
        local_evidence = self.local_evidence_head(local_hidden).squeeze(-1)
        frame_evidence = torch.logsumexp(local_evidence, dim=2) - local_evidence.new_tensor(
            float(self.field_count)
        ).log()

        attention = torch.softmax(frame_evidence / self.tau, dim=1)
        weighted_pool = torch.sum(attention.unsqueeze(-1) * temporal, dim=1)
        temporal_mean = temporal.mean(dim=1)
        temporal_std = temporal.std(dim=1, unbiased=False)

        pool_stats = torch.stack(
            (
                frame_evidence.mean(dim=1),
                frame_evidence.std(dim=1, unbiased=False),
                frame_evidence.amax(dim=1),
                frame_evidence.amin(dim=1),
                self._top_fraction_mean(frame_evidence, 0.10),
                self._top_fraction_mean(frame_evidence, 0.25),
                self._top_fraction_mean(frame_evidence, 0.50),
            ),
            dim=1,
        )
        features = self.feature_head(
            torch.cat((weighted_pool, temporal_mean, temporal_std, pool_stats), dim=1)
        )
        logits = self.classifier(features)
        return {"native_error": native_error}, logits


class CRESLoss(nn.Module):
    def __init__(self, gamma=1.0, native_weight=0.12, order_weight=0.10, order_margin=0.10):
        super().__init__()
        self.gamma = gamma
        self.native_weight = native_weight
        self.order_weight = order_weight
        self.order_margin = order_margin

    def _soft_focal_loss(self, logits, positive_probability):
        positive_probability = positive_probability.clamp(0.0, 1.0)
        target_distribution = torch.stack(
            (1.0 - positive_probability, positive_probability), dim=1
        )
        log_probability = F.log_softmax(logits, dim=1)
        probability = log_probability.exp()
        focal_factor = (1.0 - probability).pow(self.gamma)
        return -(target_distribution * focal_factor * log_probability).sum(dim=1).mean()

    def _group_ordinal_loss(self, logits, labels):
        if self.order_weight <= 0.0:
            return logits.new_zeros(())
        binary_label = labels[:, 1].long()
        score = logits[:, 1] - logits[:, 0]
        ordered_scores = []

        cover_mask = binary_label == 0
        if cover_mask.any():
            ordered_scores.append(score[cover_mask].mean())

        rate = normalize_embedding_rate(labels[:, 0])
        positive_rate = torch.unique(rate[binary_label == 1]).sort().values
        for current_rate in positive_rate:
            mask = (binary_label == 1) & torch.isclose(
                rate, current_rate, atol=1e-5, rtol=0.0
            )
            if mask.any():
                ordered_scores.append(score[mask].mean())

        if len(ordered_scores) < 2:
            return score.new_zeros(())
        penalties = [
            F.relu(left + self.order_margin - right)
            for left, right in zip(ordered_scores[:-1], ordered_scores[1:])
        ]
        return torch.stack(penalties).mean()

    def forward(self, aux, logits, labels, positive_probability):
        cls_loss = self._soft_focal_loss(logits, positive_probability)
        cover_mask = labels[:, 1] < 0.5
        if self.native_weight > 0.0 and cover_mask.any():
            native_loss = aux["native_error"][cover_mask].mean()
        else:
            native_loss = logits.new_zeros(())
        ord_loss = self._group_ordinal_loss(logits, labels)
        return cls_loss + self.native_weight * native_loss + self.order_weight * ord_loss


def random_temporal_view(inputs, labels, crop_prob, use_soft_target):
    hard_prob = labels[:, 1].float()
    if crop_prob <= 0.0 or random.random() >= crop_prob:
        return inputs, hard_prob

    ratio = random.choice(CROP_RATIOS)
    crop_length = max(1, int(round(inputs.size(1) * ratio)))
    if crop_length >= inputs.size(1):
        return inputs, hard_prob

    start = random.randint(0, inputs.size(1) - crop_length)
    cropped_inputs = inputs[:, start : start + crop_length]
    if not use_soft_target:
        return cropped_inputs, hard_prob

    rate = normalize_embedding_rate(labels[:, 0]).clamp(0.0, 1.0)
    contains_change = 1.0 - torch.pow(1.0 - rate, crop_length)
    soft_prob = torch.where(
        labels[:, 1] > 0.5, contains_change, torch.zeros_like(contains_change)
    )
    return cropped_inputs, soft_prob


@torch.no_grad()
def evaluate_val(model, val_loader, device):
    model.eval()
    scores, binary_labels, rates = [], [], []
    for inputs, labels in val_loader:
        inputs = inputs.to(device, non_blocking=True)
        _, logits = model(inputs)
        scores.append(torch.softmax(logits, dim=1)[:, 1].cpu())
        binary_labels.append(labels[:, 1].long())
        rates.append(normalize_embedding_rate(labels[:, 0]))

    positive_score = torch.cat(scores)
    binary_label = torch.cat(binary_labels)
    embedding_rate = torch.cat(rates)
    cover_mask = binary_label == 0
    positive_rates = torch.unique(embedding_rate[binary_label == 1]).sort().values
    rate_masks = [
        (binary_label == 1) & torch.isclose(embedding_rate, r, atol=1e-5, rtol=0.0)
        for r in positive_rates
    ]

    thresholds = torch.linspace(0.01, 0.99, 197)
    pred_pos = positive_score.unsqueeze(0) >= thresholds.unsqueeze(1)
    cover_recalls = (~pred_pos[:, cover_mask]).float().mean(dim=1)
    rate_recalls = [pred_pos[:, m].float().mean(dim=1) for m in rate_masks]
    mean_ba_scores = (
        0.5 * (cover_recalls.unsqueeze(1) + torch.stack(rate_recalls, dim=1))
    ).mean(dim=1)

    max_score = mean_ba_scores.max()
    cand = torch.nonzero(
        torch.isclose(mean_ba_scores, max_score, atol=1e-8, rtol=0.0), as_tuple=False
    ).flatten()
    best_idx = int(cand[torch.argmin((thresholds[cand] - 0.5).abs())])
    threshold = float(thresholds[best_idx])
    return float(mean_ba_scores[best_idx]), threshold


def pure_roc_curve_auc(y_true, y_score):
    """Exact ROC curve and AUC-ROC using only NumPy (no sklearn dependency)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-y_score, kind="mergesort")
    y_true = y_true[order]
    y_score = y_score[order]

    distinct = np.where(np.diff(y_score))[0]
    threshold_idxs = np.r_[distinct, y_true.size - 1]

    tps = np.cumsum(y_true)[threshold_idxs].astype(np.float64)
    fps = (1 + threshold_idxs - tps).astype(np.float64)

    tps = np.r_[0.0, tps]
    fps = np.r_[0.0, fps]

    tpr = tps / max(tps[-1], 1.0)
    fpr = fps / max(fps[-1], 1.0)
    auc = float(np.trapz(tpr, fpr))
    return fpr, tpr, auc


def compute_operating_metrics(y_true, y_score, threshold):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pred = (y_score >= threshold).astype(np.int64)

    cover_mask = y_true == 0
    steg_mask = y_true == 1
    rc = float((pred[cover_mask] == 0).mean())
    rs = float((pred[steg_mask] == 1).mean())
    acc = float((pred == y_true).mean())
    ba = 0.5 * (rc + rs)

    fpr, tpr, auc = pure_roc_curve_auc(y_true, y_score)
    fnr = 1.0 - tpr
    eer_idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float(0.5 * (fpr[eer_idx] + fnr[eer_idx]))

    def tpr_at_fpr(target_fpr):
        idx = np.searchsorted(fpr, target_fpr, side="right") - 1
        idx = max(0, min(idx, len(tpr) - 1))
        return float(tpr[idx])

    def fpr_at_tpr(target_tpr):
        idx = np.searchsorted(tpr, target_tpr, side="left")
        idx = max(0, min(idx, len(fpr) - 1))
        return float(fpr[idx])

    return {
        "acc": round(acc * 100.0, 2),
        "ba": round(ba * 100.0, 2),
        "rc": round(rc * 100.0, 2),
        "rs": round(rs * 100.0, 2),
        "auc": round(auc * 100.0, 2),
        "eer": round(eer * 100.0, 2),
        "tpr_at_fpr_1pct": round(tpr_at_fpr(0.01) * 100.0, 2),
        "tpr_at_fpr_5pct": round(tpr_at_fpr(0.05) * 100.0, 2),
        "tpr_at_fpr_10pct": round(tpr_at_fpr(0.10) * 100.0, 2),
        "fpr_at_tpr_80pct": round(fpr_at_tpr(0.80) * 100.0, 2),
        "fpr_at_tpr_90pct": round(fpr_at_tpr(0.90) * 100.0, 2),
    }


def load_test_dir(steg_dir, cover_dir, feature_columns, lang_filter=None):
    def read_dir(folder):
        fns = sorted(fn for fn in os.listdir(folder) if fn.endswith(".txt"))
        if lang_filter == "zh":
            fns = [fn for fn in fns if fn.startswith("Chinese")]
        elif lang_filter == "en":
            fns = [fn for fn in fns if fn.startswith("English")]
        xs = []
        for fn in fns:
            with open(os.path.join(folder, fn), "r") as f:
                arr = np.fromstring(f.read(), dtype=np.int16, sep=" ")
            # Support both 3/4-col files and 7-col files
            if arr.size % 7 == 0 and len(feature_columns) <= 7:
                mat = arr.reshape(-1, 7)[:, list(feature_columns)]
            else:
                mat = arr.reshape(-1, len(feature_columns))
            xs.append(mat)
        return np.stack(xs, axis=0)

    x_steg = read_dir(steg_dir)
    x_cover = read_dir(cover_dir)
    x = np.concatenate([x_steg, x_cover], axis=0)
    y = np.concatenate(
        [np.ones(len(x_steg), dtype=np.int64), np.zeros(len(x_cover), dtype=np.int64)]
    )
    return x, y


@torch.no_grad()
def predict_scores(model, x_np, device, batch_size=512):
    model.eval()
    ds = TensorDataset(torch.from_numpy(x_np))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    scores = []
    for (xb,) in loader:
        xb = xb.to(device, non_blocking=True)
        _, logits = model(xb)
        scores.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(scores, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-npz", type=str, required=True, help="Path to qim_train_val.npz or pms_train_val.npz")
    parser.add_argument("--variant", type=str, default="full", choices=VARIANTS)
    parser.add_argument("--seed", type=int, default=20261018)
    parser.add_argument("--lang-split", type=str, default="all", choices=("all", "zh2en", "en2zh"))
    parser.add_argument("--tau", type=float, default=0.70)
    parser.add_argument("--order-margin", type=float, default=ORDER_MARGIN)
    parser.add_argument("--epochs", type=int, default=TRAIN_EPOCHS)
    parser.add_argument("--out-dir", type=str, default="./outputs")
    parser.add_argument("--test-root", type=str, default=None, help="Parent dir containing e.g. CNV-QIM_0.1/{Steg,Cover}")
    parser.add_argument("--test-prefix", type=str, default="CNV-QIM", help="Folder prefix in test-root (CNV-QIM or PMS)")
    parser.add_argument("--rates", type=str, default="0.1,0.2,0.3,0.4,0.5")
    parser.add_argument("--hps-npz", type=str, default=None, help="Optional hps_test.npz for zero-shot HPS evaluation")
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    run_name = f"{args.variant}_{args.lang_split}_seed{args.seed}_tau{args.tau}_m{args.order_margin}"
    ckpt_path = args.checkpoint or os.path.join(args.out_dir, f"{run_name}.pt")

    t0 = time.time()
    npz = np.load(args.data_npz)
    feature_columns = tuple(int(c) for c in npz["feature_columns"].tolist())
    print(f"Loaded {args.data_npz} in {time.time() - t0:.2f}s | cols={feature_columns}")

    model = CRESNetAblation(
        feature_columns=feature_columns,
        variant=args.variant,
        tau=args.tau,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{run_name}] params={n_params:,} | device={device}")

    if not args.test_only:
        x_train = npz["x_train"]
        y_train = npz["y_train"]
        lang_train = npz["lang_train"]
        x_val = npz["x_val"]
        y_val = npz["y_val"]
        lang_val = npz["lang_val"]

        if args.lang_split == "zh2en":
            tr_m, va_m = lang_train == 0, lang_val == 0
            x_train, y_train = x_train[tr_m], y_train[tr_m]
            x_val, y_val = x_val[va_m], y_val[va_m]
        elif args.lang_split == "en2zh":
            tr_m, va_m = lang_train == 1, lang_val == 1
            x_train, y_train = x_train[tr_m], y_train[tr_m]
            x_val, y_val = x_val[va_m], y_val[va_m]

        print(f"Train={len(x_train)}, Val={len(x_val)}")

        train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
        val_ds = TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val))
        steg_idx = np.flatnonzero(y_train[:, 1] == 1).tolist()
        cover_idx = np.flatnonzero(y_train[:, 1] == 0).tolist()

        train_steg_loader = DataLoader(
            Subset(train_ds, steg_idx), batch_size=BATCH_SIZE, shuffle=True, pin_memory=True
        )
        train_cover_loader = DataLoader(
            Subset(train_ds, cover_idx), batch_size=BATCH_SIZE, shuffle=True, pin_memory=True
        )
        val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, pin_memory=True)

        # Configure loss & RASC flags per variant
        native_w = 0.0 if args.variant in ("wo_crrc", "z_only") else NATIVE_WEIGHT
        order_w = 0.0 if args.variant in ("wo_ordinal", "wo_rasc") else ORDER_WEIGHT
        gamma = 0.0 if args.variant == "wo_rasc" else FOCAL_GAMMA
        crop_prob = 0.0 if args.variant in ("wo_crop", "wo_rasc") else CROP_PROBABILITY
        use_soft = args.variant not in ("crop_hard_label", "wo_rasc")

        criterion = CRESLoss(
            gamma=gamma,
            native_weight=native_w,
            order_weight=order_w,
            order_margin=args.order_margin,
        )
        optimizer = optim.AdamW(model.parameters(), lr=TRAIN_LR, weight_decay=WEIGHT_DECAY)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6
        )

        best_ba = -1.0
        best_thr = 0.5
        stale = 0

        for epoch in range(1, args.epochs + 1):
            model.train()
            running_loss, steps = 0.0, 0
            for (sx, sy), (cx, cy) in zip(train_steg_loader, train_cover_loader):
                inputs = torch.cat((sx, cx), dim=0)
                labels = torch.cat((sy, cy), dim=0)
                perm = torch.randperm(inputs.size(0))
                inputs = inputs[perm].to(device, non_blocking=True)
                labels = labels[perm].to(device, non_blocking=True)
                inputs, pos_prob = random_temporal_view(inputs, labels, crop_prob, use_soft)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type=device.type,
                    enabled=device.type == "cuda",
                    dtype=torch.bfloat16,
                ):
                    aux, logits = model(inputs)
                    loss = criterion(aux, logits, labels, pos_prob)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                running_loss += loss.item()
                steps += 1

            if epoch % VALIDATE_EVERY != 0 and epoch != args.epochs:
                continue

            val_ba, val_thr = evaluate_val(model, val_loader, device)
            scheduler.step(val_ba)
            if val_ba > best_ba:
                best_ba = val_ba
                best_thr = val_thr
                stale = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "val_mean_ba": val_ba,
                        "threshold": val_thr,
                        "feature_columns": feature_columns,
                        "variant": args.variant,
                        "seed": args.seed,
                    },
                    ckpt_path,
                )
            else:
                stale += 1

            print(
                f"[{run_name}] ep {epoch:03d} | loss {running_loss/max(steps,1):.4f} "
                f"| val_ba {val_ba*100:.2f}% | best {best_ba*100:.2f}% | thr {val_thr:.3f}",
                flush=True,
            )
            if stale >= EARLY_STOP_PATIENCE:
                print(f"[{run_name}] Early stop at epoch {epoch}")
                break

    # Evaluation
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)
    threshold = float(ckpt["threshold"])
    results = {
        "run_name": run_name,
        "variant": args.variant,
        "lang_split": args.lang_split,
        "seed": args.seed,
        "params": n_params,
        "val_mean_ba": round(float(ckpt["val_mean_ba"]) * 100.0, 2),
        "threshold": round(threshold, 4),
        "rates": {},
    }

    test_lang = None
    if args.lang_split == "zh2en":
        test_lang = "en"
    elif args.lang_split == "en2zh":
        test_lang = "zh"

    if args.lang_split in ("zh2en", "en2zh"):
        # Evaluate on unseen target-language held-out split from npz (balanced Cover + Stego per rate)
        target_lang_id = 1 if args.lang_split == "zh2en" else 0
        x_val_all = npz["x_val"]
        y_val_all = npz["y_val"]
        lang_val_all = npz["lang_val"]
        m_lang = lang_val_all == target_lang_id
        x_tgt, y_tgt = x_val_all[m_lang], y_val_all[m_lang]
        cover_m = y_tgt[:, 1] == 0
        x_cov = x_tgt[cover_m]
        cov_scores = predict_scores(model, x_cov, device)
        for r_val in (0.1, 0.2, 0.3, 0.4):
            r_str = f"{r_val:.1f}"
            st_m = (y_tgt[:, 1] == 1) & (np.abs(y_tgt[:, 0] - r_val) < 1e-4)
            if not np.any(st_m):
                continue
            st_scores = predict_scores(model, x_tgt[st_m], device)
            # Match Cover and Stego counts for balanced evaluation
            n_bal = min(len(cov_scores), len(st_scores))
            scores = np.concatenate([st_scores[:n_bal], cov_scores[:n_bal]], axis=0)
            y_te = np.concatenate([np.ones(n_bal, dtype=np.int64), np.zeros(n_bal, dtype=np.int64)])
            m = compute_operating_metrics(y_te, scores, threshold)
            results["rates"][r_str] = m
            print(
                f"TEST CROSS-LANG {args.lang_split} {r_str} (n={2*n_bal}): "
                f"Acc={m['acc']:.2f}% | RC={m['rc']:.2f}% | RS={m['rs']:.2f}% | "
                f"AUC={m['auc']:.2f}% | EER={m['eer']:.2f}% | "
                f"TPR@1%FPR={m['tpr_at_fpr_1pct']:.2f}% | TPR@5%FPR={m['tpr_at_fpr_5pct']:.2f}%"
            )
    elif args.test_root:
        for r_str in [s.strip() for s in args.rates.split(",") if s.strip()]:
            r_dir = os.path.join(args.test_root, f"{args.test_prefix}_{r_str}")
            steg_dir = os.path.join(r_dir, "Steg")
            cover_dir = os.path.join(r_dir, "Cover")
            if not (os.path.isdir(steg_dir) and os.path.isdir(cover_dir)):
                print(f"Skip missing test dir: {r_dir}")
                continue
            x_te, y_te = load_test_dir(steg_dir, cover_dir, feature_columns, lang_filter=test_lang)
            scores = predict_scores(model, x_te, device)
            m = compute_operating_metrics(y_te, scores, threshold)
            results["rates"][r_str] = m
            print(
                f"TEST {args.test_prefix}_{r_str} ({test_lang or 'all'}): "
                f"Acc={m['acc']:.2f}% | RC={m['rc']:.2f}% | RS={m['rs']:.2f}% | "
                f"AUC={m['auc']:.2f}% | EER={m['eer']:.2f}% | "
                f"TPR@1%FPR={m['tpr_at_fpr_1pct']:.2f}% | TPR@5%FPR={m['tpr_at_fpr_5pct']:.2f}%"
            )

    if args.hps_npz and os.path.exists(args.hps_npz):
        hps = np.load(args.hps_npz)
        results["hps_zeroshot"] = {}
        for r_str in ("0.1", "0.2", "0.3", "0.4"):
            key = r_str.replace(".", "")
            if f"steg_{key}" not in hps:
                continue
            xs = hps[f"steg_{key}"][:, :, list(feature_columns)]
            xc = hps[f"cover_{key}"][:, :, list(feature_columns)]
            x_te = np.concatenate([xs, xc], axis=0)
            y_te = np.concatenate([np.ones(len(xs), dtype=np.int64), np.zeros(len(xc), dtype=np.int64)])
            scores = predict_scores(model, x_te, device)
            m = compute_operating_metrics(y_te, scores, threshold)
            results["hps_zeroshot"][r_str] = m
            print(
                f"TEST HPS_{r_str}: Acc={m['acc']:.2f}% | AUC={m['auc']:.2f}% | EER={m['eer']:.2f}%"
            )

    log_path = os.path.join(args.out_dir, "eval_results.jsonl")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(results, ensure_ascii=False) + "\n")
    print(f"Saved results to {log_path}")


if __name__ == "__main__":
    main()
