import argparse
import os
from functools import partial
from glob import glob

import numpy as np
import pandas as pd
import torch
from monai.data import CacheDataset, list_data_collate
from monai.transforms import (
    CenterSpatialCropd,
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
    Rand3DElasticd,
    RandAdjustContrastd,
    RandAffined,
    RandBiasFieldd,
    RandCoarseShuffled,
    RandFlipd,
    RandGaussianNoised,
    RandGaussianSharpend,
    RandGaussianSmoothd,
    RandKSpaceSpikeNoised,
    RandRotate90d,
    RandShiftIntensityd,
    RandZoomd,
    SpatialPadd,
)
from monai.utils import set_determinism
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.dataset import RandomAugmentations
from src.loss import ProgRnCLoss, neg_partial_log_likelihood
from src.metrics import Auc, ConcordanceIndex
from src.model import (
    ClinicMLP,
    LabelFeatureExtractor2,
    ResNet3D,
    SurvivalContrastEmbedNet,
    SurvivalContrastEmbedNet2,
    SurvivalContrastEmbedNet3,
    SurvivalContrastNet,
    SurvivalContrastNet2,
    SurvivalContrastNet3,
    SurvivalSelfAttentionNet,
    SurvivalSelfAttentionNet2,
    SurvivalSelfAttentionNet3,
)
from src.utils import _necrosis_lookup, calculate_mean_std_mhd, logger, visualize_and_save


def get_args():
    parser = argparse.ArgumentParser(description="Contrastive multi-modality survival model trainer")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--exp_n", type=str, default="proposed_mlpTab64_conEmbedNet2")
    parser.add_argument("--cv_dir", type=str, required=True)
    parser.add_argument("--image_data_dir", type=str, required=True, help="Root directory of MRI/label volumes")
    parser.add_argument("--tabular_data_path", type=str, required=True, help="Path to clinical Excel table")
    parser.add_argument("--log_dir", type=str, default=None, help="Checkpoint directory")
    parser.add_argument("--writer_dir", type=str, default=None, help="TensorBoard directory")
    parser.add_argument("--contrast_factor", type=float, default=0.5)
    parser.add_argument("--n_classes", type=int, default=4)
    parser.add_argument("--n_layers", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--batch_size", "-b", type=int, default=16, help="Use >= 8 for ProgRnCLoss triplets.")
    parser.add_argument("--valid_freq", type=int, default=10)
    parser.add_argument("--n_workers", type=int, default=4)
    parser.add_argument("--show_freq", type=int, default=10)
    parser.add_argument("--disp_freq", type=int, default=10)
    parser.add_argument("--lr", "-l", type=float, default=4e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--amp", action="store_true", help="Enable CUDA automatic mixed precision")
    parser.add_argument("--continue_training", action="store_true")
    return parser.parse_args()


def _build_fuser(exp_name, dropout):
    if "conNet1" in exp_name:
        return partial(SurvivalContrastNet, dropout_prob=dropout)
    if "conNet2" in exp_name:
        return partial(SurvivalContrastNet2)
    if "conNet3" in exp_name:
        return partial(SurvivalContrastNet3)
    if "conEmbedNet1" in exp_name:
        return partial(SurvivalContrastEmbedNet)
    if "conEmbedNet2" in exp_name:
        return partial(SurvivalContrastEmbedNet2, dropout_prob=dropout)
    if "conEmbedNet3" in exp_name:
        return partial(SurvivalContrastEmbedNet3, dropout_prob=dropout)
    if "selfAttentConNet1" in exp_name:
        return partial(SurvivalSelfAttentionNet, dropout_prob=dropout)
    if "selfAttentConNet2" in exp_name:
        return partial(SurvivalSelfAttentionNet2, dropout_prob=dropout)
    if "selfAttentConNet3" in exp_name:
        return partial(SurvivalSelfAttentionNet3, dropout_prob=dropout)
    raise ValueError(f"Unsupported model variant: {exp_name}")


def _build_optimizer(model, exp_name, lr):
    if "mlpTab" in exp_name:
        return AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    groups = []
    if hasattr(model.tabular_encoder, "make_parameter_groups"):
        groups.extend(model.tabular_encoder.make_parameter_groups())
    else:
        groups.append({"params": model.tabular_encoder.parameters()})
    groups.extend(
        [
            {"params": model.image_encoder.parameters()},
            {"params": model.label_encoder.parameters()},
            {"params": model.mlp.parameters()},
            {"params": model.out_layer.parameters()},
        ]
    )
    if "selfAttentConNet1" in exp_name:
        groups.extend(
            [
                {"params": model.attention.parameters()},
                {"params": model.img_proj.parameters()},
                {"params": model.lbl_proj.parameters()},
                {"params": model.tab_proj.parameters()},
            ]
        )
    if "selfAttentConNet2" in exp_name:
        groups.append({"params": [model.pool_weights]})
    return AdamW(groups, lr=lr, weight_decay=1e-4)


def main():
    args = get_args()
    logger.info(" ".join(f"{k}={v}" for k, v in vars(args).items()))

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    use_amp = bool(args.amp and use_cuda)
    if use_cuda:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    set_determinism(seed=args.seed)
    np.random.seed(args.seed)

    tabular_data = pd.read_excel(args.tabular_data_path, index_col=0)
    fold_dir = os.path.join(args.cv_dir, f"fold{args.fold}")
    train_patients = set(np.loadtxt(os.path.join(fold_dir, "train.txt"), dtype=str).tolist())
    val_patients = set(np.loadtxt(os.path.join(fold_dir, "valid.txt"), dtype=str).tolist())

    if not train_patients.isdisjoint(val_patients):
        raise ValueError("Data leakage detected: train and validation splits overlap.")

    all_patients = glob(os.path.join(args.image_data_dir, "*", "raw_mri_cropped.mhd"))
    train_images = [p for p in all_patients if os.path.basename(os.path.dirname(p)) in train_patients]
    val_images = [p for p in all_patients if os.path.basename(os.path.dirname(p)) in val_patients]
    train_labels = [p.replace("raw_mri_cropped", "label") for p in train_images]
    val_labels = [p.replace("raw_mri_cropped", "label") for p in val_images]
    train_tabular = [tabular_data.loc[os.path.basename(os.path.dirname(p))].values for p in train_images]
    val_tabular = [tabular_data.loc[os.path.basename(os.path.dirname(p))].values for p in val_images]

    logger.info(f"Train: {len(train_images)}, Val: {len(val_images)}")
    if not (len(train_images) == len(train_labels) == len(train_tabular)):
        raise AssertionError("Training data length mismatch.")
    if not (len(val_images) == len(val_labels) == len(val_tabular)):
        raise AssertionError("Validation data length mismatch.")

    mean, std = calculate_mean_std_mhd(train_images)
    logger.info(f"Mean: {mean}, Std: {std}")

    pad_size = (128, 256, 96)
    crop_size = (96, 96, 96)
    augmentations = [
        RandRotate90d(keys=["image", "label"], prob=0.7),
        RandFlipd(keys=["image", "label"], spatial_axis=[0], prob=0.7),
        RandFlipd(keys=["image", "label"], spatial_axis=[1], prob=0.7),
        RandFlipd(keys=["image", "label"], spatial_axis=[2], prob=0.7),
        RandZoomd(keys=["image", "label"], prob=0.7, min_zoom=0.75, max_zoom=1.25, mode=("bilinear", "nearest")),
        RandAffined(keys=["image", "label"], prob=0.7, shear_range=(0.5, 0.5, 0.5), mode=("bilinear", "nearest")),
        RandAffined(keys=["image", "label"], prob=0.7, translate_range=(16, 16, 16), mode=("bilinear", "nearest")),
        Rand3DElasticd(
            keys=["image", "label"],
            prob=0.7,
            sigma_range=(5, 7),
            magnitude_range=(50, 150),
            mode=("trilinear", "nearest"),
        ),
        RandCoarseShuffled(keys=["image"], prob=0.7, holes=5, max_holes=10, spatial_size=10, max_spatial_size=20),
        RandKSpaceSpikeNoised(keys=["image"], prob=0.7),
        RandGaussianSharpend(keys=["image"], prob=0.7),
        RandBiasFieldd(keys=["image"], prob=0.7),
        RandAdjustContrastd(keys=["image"], prob=0.7, gamma=(0.5, 2.0)),
        RandGaussianNoised(keys=["image"], prob=0.7, mean=0.0, std=0.05),
        RandGaussianSmoothd(keys=["image"], prob=0.7),
        RandShiftIntensityd(keys=["image"], prob=0.7, offsets=0.1),
    ]

    train_transforms = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            SpatialPadd(keys=["image", "label"], spatial_size=pad_size),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            CenterSpatialCropd(keys=["image", "label"], roi_size=crop_size),
            RandomAugmentations(keys=["image", "label"], transforms=augmentations, prob=1.0, n_aug=4),
            NormalizeIntensityd(keys=["image"], subtrahend=mean, divisor=std),
            EnsureTyped(keys=["image", "label"]),
        ]
    )
    val_transforms = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            SpatialPadd(keys=["image", "label"], spatial_size=pad_size),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            CenterSpatialCropd(keys=["image", "label"], roi_size=crop_size),
            NormalizeIntensityd(keys=["image"], subtrahend=mean, divisor=std),
            EnsureTyped(keys=["image", "label"]),
        ]
    )

    train_ds = CacheDataset(
        data=[
            {"image": img, "label": lbl, "tabular": tab[:5], "collapse": tab[5:6], "duration": tab[6:]}
            for img, lbl, tab in zip(train_images, train_labels, train_tabular)
        ],
        transform=train_transforms,
    )
    val_ds = CacheDataset(
        data=[
            {"image": img, "label": lbl, "tabular": tab[:5], "collapse": tab[5:6], "duration": tab[6:]}
            for img, lbl, tab in zip(val_images, val_labels, val_tabular)
        ],
        transform=val_transforms,
    )

    persistent = args.n_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.n_workers,
        pin_memory=use_cuda,
        persistent_workers=persistent,
        collate_fn=list_data_collate,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=args.n_workers,
        pin_memory=use_cuda,
        persistent_workers=persistent,
        collate_fn=list_data_collate,
    )

    log_dir = args.log_dir or os.path.join("./logs", args.exp_n, f"fold{args.fold}")
    writer_dir = args.writer_dir or os.path.join("./runs", args.exp_n, f"fold{args.fold}")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(writer_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=writer_dir)

    tab_encoder = ClinicMLP(input_dim=5, output_dim=64)
    image_encoder = ResNet3D(
        num_input_channels=1,
        out_dim=128,
        base_filters=64,
        layers=[1, 1, 1, 1],
        dropout_rate=args.dropout,
    )
    label_encoder = LabelFeatureExtractor2(num_classes=args.n_classes, d_embed=8, patch_size=8, output_dim=64)

    fuser = _build_fuser(args.exp_n, args.dropout)
    model = fuser(image_encoder=image_encoder, tabular_encoder=tab_encoder, label_encoder=label_encoder)
    if args.continue_training:
        model.load_state_dict(torch.load(os.path.join(log_dir, "final_model.pth"), map_location=device))
        logger.info("Resumed model from final_model.pth")
    model.to(device)

    loss_function = neg_partial_log_likelihood
    contrast_loss_fn = ProgRnCLoss()
    cindex = ConcordanceIndex()
    auc = Auc()

    optimizer = _build_optimizer(model, args.exp_n, args.lr)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-8)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    n_vis = 10
    best_metric = -1.0
    best_metric_epoch = -1
    best_model_path = os.path.join(log_dir, "best_model.pth")
    last_model_path = os.path.join(log_dir, "final_model.pth")

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        step = 0

        for batch_data in train_loader:
            step += 1
            image = batch_data["image"].to(device, non_blocking=True)
            label = batch_data["label"].to(device, non_blocking=True)
            if label.dim() == 4:
                label = label.unsqueeze(1)
            tabular = batch_data["tabular"].to(device, non_blocking=True)
            events = batch_data["collapse"].squeeze().to(device, non_blocking=True)
            durations = batch_data["duration"].squeeze().to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                feat, risk_scores = model(image, label.long(), None, tabular)
                surv_loss = loss_function(risk_scores, events, durations)
                contrast_loss = contrast_loss_fn(feat, durations, events)
                loss = surv_loss + args.contrast_factor * contrast_loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_val = loss.item()
            epoch_loss += loss_val
            if step % args.disp_freq == 0 or step == len(train_loader):
                logger.info(f"Epoch {epoch} [{step}/{len(train_loader)}] loss: {loss_val:.4f}")

        epoch_loss /= max(step, 1)
        writer.add_scalar("Loss/train", epoch_loss, epoch)
        writer.add_scalar("Learning_rate", scheduler.get_last_lr()[0], epoch)
        scheduler.step()

        if epoch % args.show_freq == 0:
            # Read samples on CPU directly from train_ds without cloning the dataset or using GPU.
            sample_images = []
            vis_indices = np.random.choice(len(train_ds), size=n_vis, replace=True)
            for idx in vis_indices:
                sample = train_ds[idx]
                img_np = np.asarray(sample["image"]).squeeze()
                lbl_np = np.asarray(sample["label"]).squeeze()
                mid_slice = img_np.shape[2] // 2
                sample_images.append(
                    {
                        "image": img_np[:, :, mid_slice],
                        "label": lbl_np[:, :, mid_slice],
                        "prediction": lbl_np[:, :, mid_slice],
                    }
                )
            visualize_and_save(sample_images, log_dir, epoch, _necrosis_lookup, skip_slicing=True)

        if epoch % args.valid_freq == 0:
            model.eval()
            all_risk, all_duration, all_event = [], [], []
            with torch.inference_mode(), torch.cuda.amp.autocast(enabled=use_amp):
                for val_data in val_loader:
                    image = val_data["image"].to(device, non_blocking=True)
                    label = val_data["label"].to(device, non_blocking=True)
                    if label.dim() == 4:
                        label = label.unsqueeze(1)
                    tabular = val_data["tabular"].to(device, non_blocking=True)
                    events = val_data["collapse"].to(device, non_blocking=True)
                    durations = val_data["duration"].to(device, non_blocking=True)

                    _, risk_scores = model(image, label.long(), None, tabular)
                    all_risk.append(risk_scores.unsqueeze(1))
                    all_duration.append(durations)
                    all_event.append(events)

            all_risk = torch.cat(all_risk).squeeze().cpu()
            all_duration = torch.cat(all_duration).float().squeeze().cpu()
            all_event = torch.cat(all_event).bool().squeeze().cpu()

            val_loss = loss_function(all_risk, all_event, all_duration).item() if all_event.any() else 0.0
            val_cindex = cindex(all_risk, all_event, all_duration).item() if all_event.any() else 0.0
            d_min, d_max = all_duration.min().item(), all_duration.max().item()
            val_6m_auc = auc(all_risk, all_event, all_duration, new_time=torch.tensor(6.0)).item() if (all_event.any() and d_min <= 6.0 < d_max) else 0.0
            val_24m_auc = auc(all_risk, all_event, all_duration, new_time=torch.tensor(24.0)).item() if (all_event.any() and d_min <= 24.0 < d_max) else 0.0

            logger.info(
                f"Val epoch {epoch} - loss: {val_loss:.4f}, C-index: {val_cindex:.4f}, "
                f"AUC@6: {val_6m_auc:.4f}, AUC@24: {val_24m_auc:.4f}"
            )
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("C-index/val", val_cindex, epoch)
            writer.add_scalar("AUC@6/val", val_6m_auc, epoch)
            writer.add_scalar("AUC@24/val", val_24m_auc, epoch)

            if val_cindex > best_metric:
                best_metric = val_cindex
                best_metric_epoch = epoch
                torch.save(model.state_dict(), best_model_path)
                logger.info(f"Saved best model at epoch {epoch}")

    torch.save(model.state_dict(), last_model_path)
    logger.info(f"Finished. Best C-index: {best_metric:.4f} at epoch {best_metric_epoch}")


if __name__ == "__main__":
    main()
