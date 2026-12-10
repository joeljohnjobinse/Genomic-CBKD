"""
Distillation loss functions.

  StandardKDLoss        -- vanilla Hinton KD (Hinton et al. 2015)
  ClassBalancedKDLoss    -- BKD-style: instance-balanced CE + class-reweighted
                            KD term (Zhang et al., "Balanced Knowledge
                            Distillation for Long-tailed Learning",
                            Neurocomputing 2023)
  EffectiveNumberWeights -- class weights from Cui et al. 2019 ("Class-
                            Balanced Loss Based on Effective Number of
                            Samples") -- used to instantiate the w_c in BKD
  RarityAwareKDLoss       -- OUR extension: class weight is modulated by a
                            continuous function of allele frequency rather
                            than a single pathogenic/benign class weight,
                            so ultra-rare pathogenic variants get more
                            emphasis than common-ish pathogenic ones.

All losses assume `n_classes == 2` for the genomic pathogenicity task but
are written generically over C classes.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def effective_number_weights(class_counts: torch.Tensor, beta: float = 0.999) -> torch.Tensor:
    """w_c ∝ (1-beta) / (1 - beta^n_c), normalized to mean 1.
    Cui et al. 2019. class_counts: (C,) tensor of sample counts per class."""
    eff_num = 1.0 - torch.pow(beta, class_counts.float())
    weights = (1.0 - beta) / eff_num.clamp_min(1e-12)
    weights = weights / weights.mean()
    return weights


class StandardKDLoss(nn.Module):
    """L = (1-alpha) * CE(student, y) + alpha * T^2 * KL(teacher_T || student_T)"""

    def __init__(self, alpha: float = 0.5, temperature: float = 4.0):
        super().__init__()
        self.alpha = alpha
        self.T = temperature

    def forward(self, student_logits, teacher_logits, labels):
        ce = F.cross_entropy(student_logits, labels)
        student_log_p = F.log_softmax(student_logits / self.T, dim=1)
        teacher_p = F.softmax(teacher_logits / self.T, dim=1)
        kd = F.kl_div(student_log_p, teacher_p, reduction="batchmean") * (self.T ** 2)
        loss = (1 - self.alpha) * ce + self.alpha * kd
        return loss, {"ce": ce.item(), "kd": kd.item()}


class ClassBalancedKDLoss(nn.Module):
    """BKD-style loss (Zhang et al. 2023): instance-balanced CE term plus a
    class-balanced KD term where each sample's KD contribution is scaled by
    its class weight w_c (default: effective-number weights, computed from
    the *training-set* class counts you pass in at construction time).

        L_CBKD = (1-alpha) * CE(student, y)
                 + alpha * T^2 * mean_i[ w_{y_i} * KL(p^T_i || p^S_i) ]

    This directly implements the `w_i` in the RareVarDistill note's simplified
    formula, instantiated as effective-number-of-samples class weights.
    """

    def __init__(self, class_counts: torch.Tensor, alpha: float = 0.5,
                 temperature: float = 4.0, beta: float = 0.999):
        super().__init__()
        self.alpha = alpha
        self.T = temperature
        w = effective_number_weights(class_counts, beta=beta)
        self.register_buffer("class_weights", w)

    def forward(self, student_logits, teacher_logits, labels):
        ce = F.cross_entropy(student_logits, labels)

        student_log_p = F.log_softmax(student_logits / self.T, dim=1)
        teacher_p = F.softmax(teacher_logits / self.T, dim=1)
        # per-sample KL, then reweight by class before averaging
        per_sample_kl = F.kl_div(student_log_p, teacher_p, reduction="none").sum(dim=1)
        sample_w = self.class_weights[labels]
        kd = (sample_w * per_sample_kl).mean() * (self.T ** 2)

        loss = (1 - self.alpha) * ce + self.alpha * kd
        return loss, {"ce": ce.item(), "kd": kd.item()}


class RarityAwareKDLoss(nn.Module):
    """Our extension of CBKD: sample weight is a function of BOTH class
    (pathogenic/benign) and population allele frequency, so that the
    rarest pathogenic variants receive the strongest distillation emphasis
    rather than all pathogenic variants being weighted identically.

        w_i = w_class(y_i) * w_rarity(af_i)
        w_rarity(af) = (af_ref / (af + eps)) ** gamma, clipped to [1, w_max]

    af_ref is a reference frequency (e.g. the median AF of pathogenic
    training variants); gamma controls how strongly rarity is emphasized.
    Ablate af_ref, gamma, and w_max -- see experiments/run_ablation.py.
    """

    def __init__(self, class_counts: torch.Tensor, alpha: float = 0.5,
                 temperature: float = 4.0, beta: float = 0.999,
                 af_ref: float = 1e-4, gamma: float = 0.3, w_max: float = 5.0,
                 eps: float = 1e-6):
        super().__init__()
        self.alpha = alpha
        self.T = temperature
        w = effective_number_weights(class_counts, beta=beta)
        self.register_buffer("class_weights", w)
        self.af_ref = af_ref
        self.gamma = gamma
        self.w_max = w_max
        self.eps = eps

    def forward(self, student_logits, teacher_logits, labels, af):
        ce = F.cross_entropy(student_logits, labels)

        student_log_p = F.log_softmax(student_logits / self.T, dim=1)
        teacher_p = F.softmax(teacher_logits / self.T, dim=1)
        per_sample_kl = F.kl_div(student_log_p, teacher_p, reduction="none").sum(dim=1)

        class_w = self.class_weights[labels]
        rarity_w = torch.clamp(
            (self.af_ref / (af + self.eps)) ** self.gamma, min=1.0, max=self.w_max
        )
        sample_w = class_w * rarity_w
        kd = (sample_w * per_sample_kl).mean() * (self.T ** 2)

        loss = (1 - self.alpha) * ce + self.alpha * kd
        return loss, {"ce": ce.item(), "kd": kd.item(), "mean_rarity_w": rarity_w.mean().item()}


class LTKDLoss(nn.Module):
    """Rarity-group adaptation of LTKD for binary genomic classification.

    The original many-class LTKD decomposition is adapted here to four
    allele-frequency rarity groups (common, rare, very_rare, ultra_rare).
    Cross-group KD matches the teacher/student distribution of pathogenic
    probability across rarity groups; within-group KD preserves the teacher's
    binary class distribution inside each rarity group.
    """

    def __init__(self, n_groups: int, group_ids_fn, alpha: float = 6.0,
                 beta: float = 6.0, temperature: float = 4.0):
        super().__init__()
        self.n_groups = n_groups
        self.group_ids_fn = group_ids_fn
        self.alpha = alpha
        self.beta = beta
        self.T = temperature

    def forward(self, student_logits, teacher_logits, labels, af):
        ce = F.cross_entropy(student_logits, labels)
        group_ids = self.group_ids_fn(labels, af)

        t_p = F.softmax(teacher_logits / self.T, dim=1)
        s_p = F.softmax(student_logits / self.T, dim=1)
        pathogenic_t = t_p[:, 1]
        pathogenic_s = s_p[:, 1]

        # Cross-group knowledge: compare how pathogenic probability is
        # distributed across rarity groups. This avoids summing the two
        # classifier classes, which would always equal one.
        t_group_mass = []
        s_group_mass = []
        for g in range(self.n_groups):
            mask = group_ids == g
            t_group_mass.append(pathogenic_t[mask].sum())
            s_group_mass.append(pathogenic_s[mask].sum())

        t_group_mass = torch.stack(t_group_mass)
        s_group_mass = torch.stack(s_group_mass)
        eps = 1e-8
        t_total = t_group_mass.sum().clamp_min(eps)
        s_total = s_group_mass.sum().clamp_min(eps)
        q_t = (t_group_mass / t_total).clamp_min(eps)
        q_s = (s_group_mass / s_total).clamp_min(eps)
        cross_loss = F.kl_div(q_s.log(), q_t, reduction="sum")

        # Within-group knowledge: every rarity group contributes equally,
        # preventing the common group from dominating simply because it has
        # many more samples.
        within_losses = []
        for g in range(self.n_groups):
            mask = group_ids == g
            if mask.sum() == 0:
                continue
            group_kl = F.kl_div(
                F.log_softmax(student_logits[mask] / self.T, dim=1),
                F.softmax(teacher_logits[mask] / self.T, dim=1),
                reduction="batchmean",
            )
            within_losses.append(group_kl)

        if within_losses:
            within_loss = torch.stack(within_losses).mean()
        else:
            within_loss = torch.zeros((), device=student_logits.device)

        kd = self.alpha * cross_loss + self.beta * within_loss
        loss = ce + (self.T ** 2) * kd
        return loss, {
            "ce": ce.item(),
            "kd": kd.item(),
            "cross": cross_loss.item(),
            "within": within_loss.item(),
        }

