import argparse
import os
from functools import partial
from glob import glob

import numpy as np
import pandas as pd
import torch
from monai.data import list_data_collate
from monai.transforms import (
    CenterSpatialCropd,
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
    SpatialPadd,
)
from monai.utils import set_determinism
from torch.utils.data import DataLoader

from src.dataset import MultiModalDataset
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
from src.utils import calculate_mean_std_mhd, logger


def get_args():
    parser = argparse.ArgumentParser(description="Contrastive multi-modality survival model inferencer")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--exp_n", type=str, default="proposed_mlpTab64_conEmbedNet2")
    parser.add_argument("--cv_dir", type=str, required=True)
    parser.add_argument("--image_data_dir", type=str, required=True, help="Root directory of MRI/label volumes")
    parser.add_argument("--tabular_data_path", type=str, required=True, help="Path to clinical Excel table")
    parser.add_argument("--checkpoint_path", type=str, default=None, help="Path to best_model.pth")
    parser.add_argument("--save_root", type=str, default="./results", help="Output directory")
    parser.add_argument("--n_classes", type=int, default=4)
    parser.add_argument("--n_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--amp", action="store_true", help="Enable CUDA automatic mixed precision")
    return parser.parse_args()


def _build_fuser(exp_name):
    if "conNet1" in exp_name:
        return partial(SurvivalContrastNet, dropout_prob=0.1)
    if "conNet2" in exp_name:
        return partial(SurvivalContrastNet2)
    if "conNet3" in exp_name:
        return partial(SurvivalContrastNet3)
    if "conEmbedNet1" in exp_name:
        return partial(SurvivalContrastEmbedNet)
    if "conEmbedNet2" in exp_name:
        return partial(SurvivalContrastEmbedNet2)
    if "conEmbedNet3" in exp_name:
        return partial(SurvivalContrastEmbedNet3)
    if "selfAttentConNet1" in exp_name:
        return partial(SurvivalSelfAttentionNet, dropout_prob=0.1)
    if "selfAttentConNet2" in exp_name:
        return partial(SurvivalSelfAttentionNet2, dropout_prob=0.1)
    if "selfAttentConNet3" in exp_name:
        return partial(SurvivalSelfAttentionNet3, dropout_prob=0.1)
    raise ValueError(f"Unsupported model variant: {exp_name}")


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
    test_patients = set(np.loadtxt(os.path.join(fold_dir, "test.txt"), dtype=str).tolist())
    train_patients = set(np.loadtxt(os.path.join(fold_dir, "train.txt"), dtype=str).tolist())

    if not train_patients.isdisjoint(test_patients):
        raise ValueError("Data leakage detected: train and test splits overlap.")

    all_patients = glob(os.path.join(args.image_data_dir, "*", "raw_mri_cropped.mhd"))
    test_images = [p for p in all_patients if os.path.basename(os.path.dirname(p)) in test_patients]
    test_labels = [p.replace("raw_mri_cropped", "label") for p in test_images]
    test_tabular = [tabular_data.loc[os.path.basename(os.path.dirname(p))].values for p in test_images]
    train_images = [p for p in all_patients if os.path.basename(os.path.dirname(p)) in train_patients]

    logger.info(f"Expected {len(test_patients)} test patients; loaded {len(test_images)} volumes.")
    mean, std = calculate_mean_std_mhd(train_images)
    logger.info(f"Mean: {mean}, Std: {std}")

    save_dir = os.path.join(args.save_root, args.exp_n, f"fold{args.fold}")
    os.makedirs(save_dir, exist_ok=True)

    test_transforms = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            SpatialPadd(keys=["image", "label"], spatial_size=(128, 256, 96)),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            CenterSpatialCropd(keys=["image", "label"], roi_size=(96, 96, 96)),
            NormalizeIntensityd(keys=["image"], subtrahend=mean, divisor=std),
            EnsureTyped(keys=["image", "label"]),
        ]
    )
    test_ds = MultiModalDataset(
        data=[
            {"image": img, "label": lbl, "tabular": tab[:5], "collapse": tab[5:6], "duration": tab[6:]}
            for img, lbl, tab in zip(test_images, test_labels, test_tabular)
        ],
        transform=test_transforms,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=args.n_workers,
        pin_memory=use_cuda,
        collate_fn=list_data_collate,
    )

    tab_encoder = ClinicMLP(input_dim=5, output_dim=64)
    image_encoder = ResNet3D(num_input_channels=1, out_dim=128, base_filters=64, layers=[1, 1, 1, 1])
    label_encoder = LabelFeatureExtractor2(num_classes=args.n_classes, d_embed=8, patch_size=8, output_dim=64)

    model = _build_fuser(args.exp_n)(
        image_encoder=image_encoder,
        tabular_encoder=tab_encoder,
        label_encoder=label_encoder,
    ).to(device)

    ckpt_path = args.checkpoint_path or os.path.join("./logs", args.exp_n, f"fold{args.fold}", "best_model.pth")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    all_risk, all_duration, all_event = [], [], []
    with torch.inference_mode(), torch.cuda.amp.autocast(enabled=use_amp):
        for test_data in test_loader:
            image = test_data["image"].to(device, non_blocking=True)
            label = test_data["label"].to(device, non_blocking=True)
            if label.dim() == 4:
                label = label.unsqueeze(1)
            tabular = test_data["tabular"].to(device, non_blocking=True)
            events = test_data["collapse"].to(device, non_blocking=True)
            durations = test_data["duration"].to(device, non_blocking=True)

            _, risk_scores = model(image, label.long(), None, tabular)
            all_risk.append(risk_scores.unsqueeze(1))
            all_duration.append(durations)
            all_event.append(events)

    all_risk = torch.cat(all_risk).squeeze().cpu()
    all_duration = torch.cat(all_duration).float().squeeze().cpu()
    all_event = torch.cat(all_event).bool().squeeze().cpu()

    cindex = ConcordanceIndex()
    auc = Auc()
    d_min, d_max = all_duration.min().item(), all_duration.max().item()
    trapz_fn = getattr(np, "trapezoid", np.trapz)
    iauc_times = [t for t in range(12, 121, 12) if d_min <= t < d_max]
    if len(iauc_times) >= 2 and all_event.any():
        iauc_vals = [
            auc(all_risk, all_event, all_duration, new_time=torch.tensor(float(t))).item()
            for t in iauc_times
        ]
        iauc_score = float(trapz_fn(iauc_vals, iauc_times) / (iauc_times[-1] - iauc_times[0]))
    else:
        iauc_score = float("nan")

    results = {
        "C-index": cindex(all_risk, all_event, all_duration).item() if all_event.any() else float("nan"),
        "iAUC": iauc_score,
        **{
            f"AUC at {m}": (
                auc(all_risk, all_event, all_duration, new_time=torch.tensor(float(m))).item()
                if (all_event.any() and d_min <= m < d_max)
                else float("nan")
            )
            for m in (6, 12, 24, 36, 60, 120)
        },
    }
    pd.DataFrame(results, index=[args.exp_n.split("/")[-1]]).to_excel(
        os.path.join(save_dir, "testing_results_survival.xlsx")
    )

    patient_ids = [os.path.basename(os.path.dirname(p)) for p in test_images]
    pd.DataFrame({"risk": all_risk.numpy()}, index=patient_ids).to_excel(os.path.join(save_dir, "risk_scores.xlsx"))


if __name__ == "__main__":
    main()
