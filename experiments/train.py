"""
Unified trainer covering every arm of the comparison matrix.

Adds explicit device selection:
    --device auto   -> use CUDA when available, otherwise CPU
    --device cuda   -> require CUDA
    --device cpu    -> force CPU

The existing experiment methods, hyperparameters, checkpoints, and output
format are preserved.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from experiments.data_utils import GenomicDataset
from models.teacher import build_teacher
from models.student import build_student, compression_ratio
from models.distillation import (
    StandardKDLoss,
    ClassBalancedKDLoss,
    RarityAwareKDLoss,
    LTKDLoss,
    effective_number_weights,
)
from evaluation.metrics import compute_metrics, rare_pathogenic_recall
from evaluation.rarity import stratified_metrics


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    """
    Resolve requested device.

    auto  -> CUDA if available, otherwise CPU
    cpu   -> force CPU
    cuda  -> require CUDA
    """

    if device_arg == "cpu":
        return torch.device("cpu")

    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was explicitly requested, but "
                "torch.cuda.is_available() is False. "
                "Check that a CUDA-enabled PyTorch build is installed."
            )

        return torch.device("cuda")

    # auto
    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


def train_loop(
    model,
    loader,
    optimizer,
    loss_fn,
    epochs,
    device,
    teacher=None,
    needs_af=False,
    max_batches=None,
):
    model.train()

    total_batches = len(loader)

    for epoch in range(epochs):
        epoch_start = time.time()

        running_loss = 0.0
        batch_idx = 0

        for batch_idx, batch in enumerate(loader, start=1):

            if needs_af:
                x, y, af = batch
                af = af.to(device)
            else:
                x, y = batch[0], batch[1]

            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            student_logits = model(x)

            if teacher is not None:

                with torch.no_grad():
                    teacher_logits = teacher(x)

                if needs_af:
                    loss, _ = loss_fn(
                        student_logits,
                        teacher_logits,
                        y,
                        af,
                    )
                else:
                    loss, _ = loss_fn(
                        student_logits,
                        teacher_logits,
                        y,
                    )

            else:
                loss = loss_fn(
                    student_logits,
                    y,
                )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss detected at epoch {epoch + 1}. "
                    "This usually means the input features or model "
                    "logits contain NaN/Inf."
                )

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if batch_idx == 1 or batch_idx % 10 == 0:
                print(
                    f"Epoch {epoch + 1}/{epochs} | "
                    f"batch {batch_idx}/{total_batches} | "
                    f"loss={loss.item():.6f}",
                    flush=True,
                )

            if (
                max_batches is not None
                and batch_idx >= max_batches
            ):
                break

        if batch_idx == 0:
            raise RuntimeError("No batches were processed.")

        print(
            f"Epoch {epoch + 1}/{epochs} complete | "
            f"avg_loss={running_loss / batch_idx:.6f} | "
            f"time={time.time() - epoch_start:.2f}s",
            flush=True,
        )


@torch.no_grad()
def evaluate(
    model,
    X,
    y,
    af,
    rarity_bin,
    device,
):
    model.eval()

    logits = model(
        X.to(device)
    )

    if not torch.isfinite(logits).all():
        raise RuntimeError(
            "Model produced non-finite logits during evaluation. "
            "Check preprocessing and training data for NaN/Inf values."
        )

    prob = (
        F.softmax(logits, dim=1)[:, 1]
        .cpu()
        .numpy()
    )

    if not np.isfinite(prob).all():
        raise RuntimeError(
            "Model produced non-finite probabilities during evaluation."
        )

    y_np = y.numpy()

    overall = compute_metrics(
        y_np,
        prob,
    )

    overall["rare_pathogenic_recall"] = (
        rare_pathogenic_recall(
            y_np,
            prob,
            rarity_bin,
        )
    )

    strat = stratified_metrics(
        y_np,
        prob,
        rarity_bin,
    )

    return overall, strat, prob


def build_loss(
    method,
    class_counts,
    device,
    hp,
):

    class_counts = class_counts.to(device)

    if method == "standard_kd":

        return (
            StandardKDLoss(
                alpha=hp["alpha"],
                temperature=hp["temperature"],
            ),
            False,
        )

    if method == "cbkd":

        return (
            ClassBalancedKDLoss(
                class_counts,
                alpha=hp["alpha"],
                temperature=hp["temperature"],
                beta=hp["cb_beta"],
            ),
            False,
        )

    if method == "rarity_cbkd":

        return (
            RarityAwareKDLoss(
                class_counts,
                alpha=hp["alpha"],
                temperature=hp["temperature"],
                beta=hp["cb_beta"],
                af_ref=hp["rarity_af_ref"],
                gamma=hp["rarity_gamma"],
                w_max=hp["rarity_w_max"],
            ),
            True,
        )

    if method == "ltkd":

        def group_ids_fn(
            labels,
            af,
            device=device,
        ):
            # Preserve the existing adapted LTKD implementation.
            rare = (
                af < 0.001
            ).long()

            return (
                labels.long() * 2 + rare
            ).to(device)

        return (
            LTKDLoss(
                n_groups=4,
                group_ids_fn=group_ids_fn,
                alpha=hp["ltkd_alpha"],
                beta=hp["ltkd_beta"],
                temperature=hp["temperature"],
            ),
            True,
        )

    raise ValueError(method)


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--data",
        required=True,
    )

    ap.add_argument(
        "--method",
        required=True,
        choices=[
            "teacher",
            "compressed_baseline",
            "weighted_baseline",
            "standard_kd",
            "cbkd",
            "rarity_cbkd",
            "ltkd",
        ],
    )

    ap.add_argument(
        "--preset",
        default="4x",
        choices=[
            "2x",
            "4x",
            "8x",
            "16x",
        ],
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    ap.add_argument(
        "--epochs",
        type=int,
        default=30,
    )

    ap.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Limit batches per epoch for quick tests",
    )

    ap.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    ap.add_argument(
        "--lr",
        type=float,
        default=1e-3,
    )

    ap.add_argument(
        "--teacher-ckpt",
        default=None,
        help="Required for KD-family methods",
    )

    ap.add_argument(
        "--out",
        required=True,
    )

    # NEW
    ap.add_argument(
        "--device",
        default="auto",
        choices=[
            "auto",
            "cpu",
            "cuda",
        ],
        help=(
            "Execution device: "
            "auto uses CUDA when available; "
            "cpu forces CPU; "
            "cuda requires CUDA."
        ),
    )

    # Distillation hyperparameters

    ap.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="CE/KD balance for standard_kd/cbkd/rarity_cbkd",
    )

    ap.add_argument(
        "--temperature",
        type=float,
        default=4.0,
    )

    ap.add_argument(
        "--cb-beta",
        type=float,
        default=0.999,
        help="effective-number-of-samples beta",
    )

    ap.add_argument(
        "--rarity-af-ref",
        type=float,
        default=1e-4,
    )

    ap.add_argument(
        "--rarity-gamma",
        type=float,
        default=0.3,
    )

    ap.add_argument(
        "--rarity-w-max",
        type=float,
        default=5.0,
    )

    ap.add_argument(
        "--ltkd-alpha",
        type=float,
        default=6.0,
    )

    ap.add_argument(
        "--ltkd-beta",
        type=float,
        default=6.0,
    )

    args = ap.parse_args()

    hp = {
        "alpha": args.alpha,
        "temperature": args.temperature,
        "cb_beta": args.cb_beta,
        "rarity_af_ref": args.rarity_af_ref,
        "rarity_gamma": args.rarity_gamma,
        "rarity_w_max": args.rarity_w_max,
        "ltkd_alpha": args.ltkd_alpha,
        "ltkd_beta": args.ltkd_beta,
    }

    set_seed(
        args.seed
    )

    device = resolve_device(
        args.device
    )

    print(
        f"Device: {device}",
        flush=True,
    )

    if device.type == "cuda":

        print(
            f"GPU: {torch.cuda.get_device_name(0)}",
            flush=True,
        )

        print(
            f"PyTorch CUDA build: {torch.version.cuda}",
            flush=True,
        )

    ds = GenomicDataset(
        args.data
    )

    Xtr, ytr, af_tr, rb_tr = (
        ds.get_split("train")
    )

    Xva, yva, af_va, rb_va = (
        ds.get_split("val")
    )

    Xte, yte, af_te, rb_te = (
        ds.get_split("test")
    )

    class_counts = (
        ds.class_counts("train")
    )

    print(
        f"Training samples: {len(Xtr)} | "
        f"validation: {len(Xva)} | "
        f"test: {len(Xte)} | "
        f"features: {ds.n_features}",
        flush=True,
    )

    # ============================================================
    # TEACHER
    # ============================================================

    if args.method == "teacher":

        model = (
            build_teacher(
                ds.n_features
            )
            .to(device)
        )

        loader = DataLoader(
            TensorDataset(
                Xtr,
                ytr,
            ),
            batch_size=args.batch_size,
            shuffle=True,
        )

        opt = torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=1e-5,
        )

        train_loop(
            model,
            loader,
            opt,
            F.cross_entropy,
            args.epochs,
            device,
            max_batches=args.max_batches,
        )

        torch.save(
            model.state_dict(),
            args.out.replace(
                ".json",
                ".pt",
            ),
        )

        n_params = (
            model.n_params
        )

        ratio = 1.0

    # ============================================================
    # COMPRESSED / WEIGHTED BASELINE
    # ============================================================

    elif args.method in (
        "compressed_baseline",
        "weighted_baseline",
    ):

        model = (
            build_student(
                ds.n_features,
                preset=args.preset,
            )
            .to(device)
        )

        loader = DataLoader(
            TensorDataset(
                Xtr,
                ytr,
            ),
            batch_size=args.batch_size,
            shuffle=True,
        )

        opt = torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=1e-5,
        )

        if args.method == "weighted_baseline":

            # IMPORTANT:
            # Use the beta supplied by the command.
            # Your actual experiment uses --cb-beta 0.99999.

            w = (
                effective_number_weights(
                    class_counts,
                    beta=args.cb_beta,
                )
                .to(device)
            )

            print(
                f"Class-balanced weights: "
                f"{w.detach().cpu().numpy()}",
                flush=True,
            )

            loss_fn = (
                lambda logits, y:
                F.cross_entropy(
                    logits,
                    y,
                    weight=w,
                )
            )

        else:

            loss_fn = (
                F.cross_entropy
            )

        train_loop(
            model,
            loader,
            opt,
            loss_fn,
            args.epochs,
            device,
            max_batches=args.max_batches,
        )

        # Only instantiate the teacher architecture to calculate
        # parameter compression.
        #
        # IMPORTANT:
        # No teacher checkpoint is required here.

        teacher = (
            build_teacher(
                ds.n_features
            )
            .to(device)
        )

        n_params = (
            model.n_params
        )

        ratio = (
            compression_ratio(
                teacher,
                model,
            )
        )

    # ============================================================
    # KD FAMILY
    # ============================================================

    else:

        if not args.teacher_ckpt:

            raise ValueError(
                "--teacher-ckpt is required "
                "for KD-family methods."
            )

        teacher = (
            build_teacher(
                ds.n_features
            )
            .to(device)
        )

        teacher.load_state_dict(
            torch.load(
                args.teacher_ckpt,
                map_location=device,
            )
        )

        teacher.eval()

        for p in teacher.parameters():

            p.requires_grad_(
                False
            )

        model = (
            build_student(
                ds.n_features,
                preset=args.preset,
            )
            .to(device)
        )

        loss_fn, needs_af = (
            build_loss(
                args.method,
                class_counts,
                device,
                hp,
            )
        )

        if needs_af:

            loader = DataLoader(
                TensorDataset(
                    Xtr,
                    ytr,
                    af_tr,
                ),
                batch_size=args.batch_size,
                shuffle=True,
            )

        else:

            loader = DataLoader(
                TensorDataset(
                    Xtr,
                    ytr,
                ),
                batch_size=args.batch_size,
                shuffle=True,
            )

        opt = torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=1e-5,
        )

        train_loop(
            model,
            loader,
            opt,
            loss_fn,
            args.epochs,
            device,
            teacher=teacher,
            needs_af=needs_af,
            max_batches=args.max_batches,
        )

        n_params = (
            model.n_params
        )

        ratio = (
            compression_ratio(
                teacher,
                model,
            )
        )

    # ============================================================
    # EVALUATION
    # ============================================================

    test_overall, test_strat, _ = (
        evaluate(
            model,
            Xte,
            yte,
            af_te,
            rb_te,
            device,
        )
    )

    val_overall, _, _ = (
        evaluate(
            model,
            Xva,
            yva,
            af_va,
            rb_va,
            device,
        )
    )

    result = {
        "method": args.method,
        "preset": args.preset,
        "seed": args.seed,
        "device": str(device),
        "n_params": n_params,
        "compression_ratio": ratio,
        "test": test_overall,
        "val": val_overall,
        "test_stratified": (
            test_strat
            .reset_index()
            .to_dict(
                orient="records"
            )
        ),
    }

    os.makedirs(
        os.path.dirname(
            args.out
        ) or ".",
        exist_ok=True,
    )

    with open(
        args.out,
        "w",
    ) as f:

        json.dump(
            result,
            f,
            indent=2,
        )

    torch.save(
        model.state_dict(),
        args.out.replace(
            ".json",
            ".pt",
        ),
    )

    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k != "test_stratified"
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()