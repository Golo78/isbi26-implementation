"""Evaluate latent-space test-time adaptation driven by the confidence predictor.

Keeps the input image fixed and adapts a per-channel affine transform of the latent
features at a subset of the score-predictor swivels, by gradient ascent on the predicted
score mu-hat.  Reports true Dice before and after adaptation per domain, plus the full
per-step trace needed to diagnose whether predicted gains are real gains.

Three switches select the experiment (all default to the original behaviour and are
independent of each other -- run one at a time):

  ++tta.objective=oracle-dice   ORACLE: ascend the TRUE (soft) Dice instead of mu-hat.
                                Uses labels, not deployable; gives the upper bound of what
                                latent adaptation could achieve with a perfect quality
                                estimate, i.e. isolates how much of the gain depends on
                                the mu-hat / true-Dice correlation.
  ++tta.objective=none          no score term: only the descent terms below drive the
                                adaptation (e.g. log(1 + FP + FN) alone, experiment 8).
                                mu-hat is still recorded, but never enters the objective.
  ++tta.placement=pre           Move the latent adapter from post-norm to PRE-norm.
  ++tta.kappa_weight=0.1        Descend the predictive uncertainty (Beta sigma, or
                                -log kappa via ++tta.kappa_objective=log-kappa)
                                simultaneously with the ascent on the score.

  ++tta.adapt_logits=true       Add a per-channel affine on the UNet logits (in addition to
                                `adapt_sites`; `++tta.adapt_sites=[]` for logits only).
  ++tta.size_weight=1.0         SIZE ORACLE: descend the log-size error of the mask against
                                G_hat = |P_0| - FP_0 + FN_0, computed once per image from
                                the TRUE FP/FN of the un-adapted mask (labels!), simultaneously
                                with the ascent.  ++tta.size_noise=0.2 multiplies FP_0 and FN_0
                                by independent (1 + U(-0.2, 0.2)) factors (a head that
                                predicts FP/FN only approximately).
  ++tta.fpfn_weight=1.0         FP/FN ORACLE: descend log(1 + FP) + log(1 + FN) of the CURRENT
                                soft mask against the labels at every step (anchor 0),
                                simultaneously with the ascent (a head that predicts FP and
                                FN perfectly for every adapted mask).
  ++tta.fpfn_form=joint         descend log(1 + FP + FN) instead (default `separate` above,
                                which is already minimal when FP = 0 or FN = 0).
  ++tta.fpfn_fn_weight=3.0      weight a on FN inside the FP/FN term: log(1 + FP + a * FN).
  ++tta.fpfn_source=head        FP/FN HEAD: the same term, but with FP and FN predicted by a
                                trained FP/FN head (model/fpfn_head.py) instead of the
                                labels -- label-free.  The head is looked up in
                                tta.fpfn_head_dir by tta.fpfn_head_name (default: fpfn_<k> for
                                ckpt_name cleanHalf_<k>) or given by tta.fpfn_head_ckpt.
                                Setting tta.fpfn_head_name with the default source (oracle)
                                only records the head's predictions along the run.
                                Separate FP / FN heads: tta.fpfn_head_name is the FP-only head,
                                tta.fpfn_head_name_fn (or tta.fpfn_head_ckpt_fn) the FN-only head.
  ++tta.fpfn_source=pseudo      PSEUDO-LABEL ORACLE: the oracle formula FP = sum p(1 - g_hat),
                                FN = sum (1 - p) g_hat, but against a CORRUPTED label map
                                g_hat (fixed per image, no gradient) -- how good must a dense
                                error-map / pseudo-label head be?  ++tta.pseudo_mode selects
                                the corruption, ++tta.pseudo_level its strength:
                                  recall  g_hat = P_0 with a fraction `level` of P_0's error
                                          pixels corrected (spatially coherent blobs of
                                          ~tta.pseudo_cell px).  1 = oracle, 0 = g_hat = P_0
                                          (self-training: nothing to correct).
                                  morph   g_hat = GT dilated (level > 0) / eroded (level < 0)
                                          by |level| px (disk): a systematic boundary bias.
                                The reported FP / FN / Dice stay against the TRUE labels;
                                pseudo_dice / pseudo_fp / pseudo_fn rate g_hat itself.

Every run stores the hard FP / FN counts and mask sizes before and after adaptation, so
over- vs. under-segmentation can be read off for any objective.

Regardless of the switches, the un-adapted predictions are summarised with their Beta
credible intervals (coverage of the true Dice per nominal level), so the kappa bounds of
the current model can be inspected from the same run.

Every run also computes a THRESHOLD ORACLE on the un-adapted logits: per image, the one
global logit threshold t (binary: `logits > t`; multi-class: per-class logit biases before
argmax) that maximizes the true hard Dice, found by grid search.  It needs labels and is the
reference the "best" TTA results are compared against: anything the adaptation achieves
beyond it is more than recalibrating the final decision threshold.  In addition,
`tta.n_examples` images per domain are snapshotted (image, GT, masks before / at the best
TTA step / after TTA / at the oracle threshold) and plotted by `plot_latent_tta.py` into
`<save_dir>/plots/` together with their predicted-vs-actual Dice and kappa trajectories.
`tta.example_indices` replaces the evenly spaced snapshots by an explicit list of dataset
indices; with `tta.examples_only` only the test domain is evaluated and only the batches
containing them are adapted (re-running selected cases of an earlier run; all per-image
results then cover those batches only).
The score predictor's `hook_placement` is taken from the checkpoint metadata.

Written as a standalone app rather than a Lightning `predict_step` so that autograd mode,
precision and batch size are under direct control.

Example
-------
    python eval_latent_tta.py \
        +data=pmri ++data.split=threet-to-onepointfivet \
        +trainer=score_predictor_trainer \
        +unet=monai_unet ++unet.out_channels=1 \
        +model=score_predictor ++model.num_classes=2 \
        ++model.swivels=first-embedding-last \
        +tta=latent_affine \
        ++ckpt_name=cleanHalf_0
"""

import sys, os, glob, pickle as pkl
from typing import Dict, List

import hydra
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

sys.path.append("../")
from data_utils import get_data_module
from model.unet import get_unet_module
from utils import find_unet_checkpoint, check_loader_version, resolve_recorded_unet, results_subdir
from model.score_adapter import get_score_prediction_module
from model.latent_adapter import (
    LOGITS_SITE,
    resolve_swivels,
    attach_latent_adapters,
    reset_adapters,
    # latent_parameters,
    # latent_penalty,
    run_latent_tta,
)
from losses import unified_score_loss, soft_dice_from_logits, soft_fp_fn_from_logits, fp_fn_counts
from model.fpfn_head import load_fpfn_head, attach_fpfn_head, find_fpfn_head_checkpoint, FPFN_HEAD
from model.calibration import interval_report, format_interval_report
from plot_latent_tta import plot_all


def make_score_fn(target: torch.Tensor, num_classes: int, metric_type: str = "dice"):
    """Diagnostic-only true-score callback. Never used in the adaptation objective."""

    def score_fn(logits: torch.Tensor) -> torch.Tensor:
        preds = (
            (logits > 0).long()
            if logits.shape[1] == 1
            else logits.argmax(1, keepdim=True)
        )
        dummy = torch.zeros(logits.size(0), num_classes, 2, device=logits.device)
        dummy[..., 0] = 0.5
        dummy[..., 1] = 1.0
        _, _, true_score = unified_score_loss(
            predicted_segmentation=preds,
            target_segmentation=target,
            prediction=dummy,
            metric_type=metric_type,
            num_classes=num_classes,
            return_scores=True,
            use_heads="aggregate",
            kappa_reg_weight=0.0,
            beta=0.0,
            likelihood="beta",
        )
        return true_score[:, 0].detach()

    return score_fn


def make_soft_dice_fn(target: torch.Tensor, num_classes: int):
    """Differentiable true-Dice callback (ORACLE objective / diagnostic).

    Unlike `make_score_fn` this keeps the graph, so it can drive the ascent when
    `tta.objective=oracle-dice`.  It reads the ground truth and is therefore only ever an
    upper-bound experiment, never a deployable method.
    """

    def oracle_fn(logits: torch.Tensor) -> torch.Tensor:
        return soft_dice_from_logits(
            logits=logits, target_segmentation=target, num_classes=num_classes
        )

    return oracle_fn


def make_hard_fpfn_fn(target: torch.Tensor, num_classes: int):
    """True FP / FN of the HARD mask per step (diagnostic only, no graph)."""

    def hard_fpfn_fn(logits: torch.Tensor):
        fp, fn, _, _ = fp_fn_counts(hard_labels(logits), target, num_classes)
        return fp, fn

    return hard_fpfn_fn


def make_fpfn_fn(target: torch.Tensor, num_classes: int):
    """Differentiable true soft FP / FN callback (ORACLE objective / diagnostic)."""

    def fpfn_fn(logits: torch.Tensor):
        return soft_fp_fn_from_logits(logits, target, num_classes)

    return fpfn_fn


@torch.no_grad()
def make_size_target(
    logits0: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    noise: float = 0.0,
    generator: torch.Generator = None,
) -> Dict[str, torch.Tensor]:
    """ORACLE size target from the true FP / FN counts of the UN-adapted mask.

    G_hat = |P_0| - FP_0 * (1 + e_fp) + FN_0 * (1 + e_fn), per image and foreground class,
    with e ~ U(-noise, noise) drawn independently for FP and FN (noise = 0: G_hat = |G|).
    It needs labels and only simulates a head that predicts FP / FN once before the
    adaptation; the target is fixed for the whole run.

    Returns [B, C-1] tensors (cpu except `target`): target (on the logits' device),
    fp, fn, pred_size, gt_size and eps [B, C-1, 2] (fp, fn).
    """
    fp, fn, p_size, g_size = fp_fn_counts(hard_labels(logits0), target, num_classes)
    # drawn on the cpu with a seeded generator, so the noise does not depend on the GPU
    eps = (torch.rand(*fp.shape, 2, generator=generator) * 2 - 1) * float(noise)
    fp, fn, p_size, g_size = fp.cpu(), fn.cpu(), p_size.cpu(), g_size.cpu()
    g_hat = (p_size - fp * (1 + eps[..., 0]) + fn * (1 + eps[..., 1])).clamp_min(0)
    return {
        "target": g_hat.to(logits0.device),
        "fp": fp, "fn": fn, "pred_size": p_size, "gt_size": g_size, "eps": eps,
    }


@torch.no_grad()
def make_pseudo_target(
    logits0: torch.Tensor,
    target: torch.Tensor,
    mode: str,
    level: float,
    cell: int = 16,
    generator: torch.Generator = None,
) -> torch.Tensor:
    """Corrupted label map g_hat [B, H, W] (long) for the PSEUDO-LABEL oracle.

    It needs labels and only simulates a dense head that tells WHERE the errors are:
      recall : start from the un-adapted hard mask P_0 and correct a fraction `level` of its
               error pixels (P_0 != G).  The corrected pixels are chosen by a smooth random
               field (uniform noise on a grid of `cell` px, bilinearly upsampled), so whole
               regions are found or missed together rather than isolated pixels.
      morph  : the GT dilated (level > 0) or eroded (level < 0) by round(|level|) px with a
               disk (binary only).
    The noise is drawn on the cpu with `generator`, so it does not depend on the GPU.
    """
    p0 = hard_labels(logits0).long()                      # [B, H, W]
    g = target.reshape(p0.shape).long()
    if mode == "recall":
        level = float(level)
        if not 0.0 <= level <= 1.0:
            raise ValueError(f"pseudo_level for mode 'recall' must be in [0, 1], got {level}")
        B, H, W = p0.shape
        coarse = torch.rand(B, 1, H // cell + 2, W // cell + 2, generator=generator)
        field = torch.nn.functional.interpolate(
            coarse, size=(H, W), mode="bilinear", align_corners=False
        )[:, 0].to(p0.device)
        err = p0 != g
        sel = torch.zeros_like(err)
        for b in range(B):
            vals = field[b][err[b]]
            k = int(round(level * vals.numel()))
            if k > 0:
                thr = vals.kthvalue(k).values
                sel[b] = err[b] & (field[b] <= thr)
        return torch.where(sel, g, p0)
    if mode == "morph":
        if int(g.max()) > 1:
            raise ValueError("pseudo_mode 'morph' is implemented for binary labels only")
        r = int(round(abs(float(level))))
        if r == 0:
            return g
        yy, xx = torch.meshgrid(torch.arange(-r, r + 1), torch.arange(-r, r + 1), indexing="ij")
        disk = ((yy ** 2 + xx ** 2) <= r * r).float().to(g.device)[None, None]
        hits = torch.nn.functional.conv2d(g[:, None].float(), disk, padding=r)[:, 0]
        if level > 0:  # dilation: any GT pixel under the disk
            return (hits > 0.5).long()
        return (hits > disk.sum() - 0.5).long()  # erosion: disk fully inside the GT
    raise ValueError(f"unknown pseudo_mode {mode!r} (recall | morph)")


def hard_labels(logits: torch.Tensor) -> torch.Tensor:
    """[B,C,H,W] logits -> [B,H,W] uint8 labels (threshold 0 / argmax)."""
    if logits.shape[1] == 1:
        return (logits[:, 0] > 0).to(torch.uint8)
    return logits.argmax(1).to(torch.uint8)


def threshold_grid(lo: float, hi: float, num: int) -> torch.Tensor:
    """Logit-threshold candidates, always containing 0, ordered by |t|.

    The |t| ordering makes `argmax` resolve ties towards the smallest shift, so an image
    whose Dice is flat around the default threshold reports t = 0 rather than an
    arbitrary grid edge.
    """
    grid = torch.cat([torch.linspace(float(lo), float(hi), int(num)), torch.zeros(1)])
    grid = torch.unique(grid)
    return grid[grid.abs().argsort(stable=True)]


@torch.no_grad()
def threshold_oracle(logits: torch.Tensor, score_fn, shifts: torch.Tensor, sweeps: int = 2):
    """ORACLE: best true hard score reachable by moving only the final decision threshold.

    One threshold per image (not per pixel -- a per-pixel threshold could reproduce the
    ground truth exactly and would bound nothing).  Needs labels via `score_fn`.

    binary  : pred = logits > t, t from `shifts`; exhaustive, returns the full [B, T]
              score matrix so a domain-wide single threshold can be read off as well.
    C > 2   : pred = argmax(logits + b) with a per-class bias b (background fixed at 0),
              coordinate ascent over the foreground classes; `scores` is None.

    t = 0 / b = 0 is always a candidate, so the oracle is never below the un-adapted score.
    """
    if logits.shape[1] == 1:
        scores = torch.stack([score_fn(logits - t) for t in shifts.tolist()], dim=1).cpu()  # [B,T]
        idx = scores.argmax(1)
        best_t = shifts[idx]
        pred = hard_labels(logits - best_t.to(logits.device).view(-1, 1, 1, 1))
        return {
            "dice": scores.gather(1, idx[:, None]).squeeze(1),
            "shift": best_t[:, None],
            "pred": pred,
            "scores": scores,
        }

    B, C = logits.shape[:2]
    bias = torch.zeros(B, C, device=logits.device)
    best = score_fn(logits)
    for _ in range(sweeps):
        for c in range(1, C):
            for t in shifts.tolist():
                cand = bias.clone()
                cand[:, c] = t
                s = score_fn(logits + cand[:, :, None, None])
                better = s > best
                best = torch.where(better, s, best)
                bias[better.to(bias.device)] = cand[better.to(bias.device)]
    return {
        "dice": best,
        "shift": bias.cpu(),
        "pred": hard_labels(logits + bias[:, :, None, None]),
        "scores": None,
    }


@torch.no_grad()
def check_head_reads_adapted(wrapper, adapters, placement, input_shape, device) -> None:
    """Fail fast if the QC head does not see what the latent/logit adapters produce.

    Shifts one adapter at a time by beta=1 and compares what the head records at that
    adapter's site against all adapters at identity.  Where the head reads a site post-norm
    (and the adapter is post-norm) the recorded features must move by exactly +1; the
    head's logits input must move by +1 under the logit adapter.
    """
    x = torch.randn(tuple(input_shape), device=device)

    def head_inputs():
        logits = wrapper(x)
        rec = {a.swivel: a.output[1].detach().clone() for a in wrapper.adapters}
        rec[LOGITS_SITE] = logits.detach().clone()  # the wrapper hands its logits to the head
        return rec

    head_swivels = {a.swivel for a in wrapper.adapters}
    checks = [
        a for a in adapters
        if a.swivel == LOGITS_SITE
        or (placement == "post" and wrapper.placement == "post" and a.swivel in head_swivels)
    ]
    reset_adapters(adapters)
    base = head_inputs()
    for a in checks:
        a.beta[:1] = 1.0
        delta = (head_inputs()[a.swivel] - base[a.swivel]).mean().item()
        a.reset()
        site = a.swivel
        if abs(delta - 1.0) > 1e-3:
            raise RuntimeError(
                f"head input at {site} moved by {delta:.4f} under an adapter shift of 1.0 "
                f"-- the score predictor does not read the adapted features"
            )
    if checks:
        print(f"[info] verified head reads adapted features at: {[a.swivel for a in checks]}")


def concat_per_step(chunks: List[torch.Tensor]) -> torch.Tensor:
    """Concatenate per-batch [B, S] step matrices into one [N, S_max] matrix.

    Batches only differ in S when an early-stopping rule fires at different points; the
    short ones are padded with NaN so that column k always means "after k ascent steps".
    Use nan-aware reductions on the result.
    """
    if not chunks:
        return torch.empty(0)
    s_max = max(c.shape[1] for c in chunks)
    padded = [
        c
        if c.shape[1] == s_max
        else torch.cat(
            [c, c.new_full((c.shape[0], s_max - c.shape[1]), float("nan"))], dim=1
        )
        for c in chunks
    ]
    return torch.cat(padded, dim=0)


def find_score_predictor_checkpoint(
    base_dir: str, dataset: str, split: str, name: str = "", subdir: str = "", kind: str = "auto"
) -> str:
    # `kind` picks between the checkpoints of one run (filename tags `_val-` = best val_loss,
    # `_last-` = last epoch, trainer.save_last_ckpt).  'auto' (default): if the matches contain
    # both tags, take `_val-`; otherwise the old behaviour (first match in sorted order).
    # `subdir` names the subfolder of pre-trained/score-predictors to search; the post-norm
    # logits variant is the default.  NOTE it used to be *appended* to that default, so
    # passing ++ckpt_subdir=<default> resolved to <default>/<default> and found nothing.
    folder = subdir or "post-norm_with_logits"
    root = os.path.join(base_dir, folder)
    pattern = os.path.join(
        root,
        f"{dataset}_{split}_*{name}*.ckpt" if name else f"{dataset}_{split}_*.ckpt",
    )
    matches = sorted(glob.glob(pattern))
    if kind not in ("auto", "val", "last"):
        raise ValueError(f"ckpt_kind must be auto, val or last, got {kind!r}")
    tagged = {t: [m for m in matches if f"_{t}-" in os.path.basename(m)] for t in ("val", "last")}
    if kind in ("val", "last"):
        matches = tagged[kind]
    elif tagged["val"] and tagged["last"]:
        matches = tagged["val"]
    if not matches:
        raise FileNotFoundError(f"No score predictor checkpoint matching {pattern} (kind={kind})")
    if len(matches) > 1:
        print(
            f"[info] {len(matches)} checkpoints matched; using {os.path.basename(matches[0])}"
        )
    return matches[0]


@hydra.main(config_path="../configs", version_base=None)
def main(cfg):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    num_classes = cfg.model.num_classes
    metric_type = getattr(cfg.model, "loss_fn", "dice")
    cfg_tta = cfg.tta

    print(OmegaConf.to_yaml(cfg))

    # ---- data -----------------------------------------------------------------------
    datamodule = get_data_module(cfg=cfg.data)
    datamodule.setup("test")

    # ---- confidence predictor (first: it names the U-Net it was trained on) --------------
    legacy = bool(getattr(cfg.data, "legacy_resampling", False))
    sp_ckpt = getattr(cfg, "ckpt_path", None)
    if not sp_ckpt:
        sp_ckpt = find_score_predictor_checkpoint(
            os.path.join(cfg.trainer.root_dir, cfg.trainer.ckpt_dir),
            dataset=cfg.data.dataset,
            split=cfg.data.split,
            name=str(getattr(cfg, "ckpt_name", "") or ""),
            subdir=str(getattr(cfg, "ckpt_subdir", "") or ""),
            kind=str(getattr(cfg, "ckpt_kind", "auto") or "auto"),
        )
    print(f"[info] score predictor: {os.path.basename(sp_ckpt)}")
    check_loader_version(sp_ckpt, dataset=cfg.data.dataset, legacy_resampling=legacy, what="score predictor")
    ckpt_meta = (
        torch.load(str(sp_ckpt), map_location="cpu", weights_only=False)
        .get("hyper_parameters", {})
        .get("metadata")
        or {}
    )
    if "legacy_resampling" in ckpt_meta and bool(ckpt_meta["legacy_resampling"]) != legacy:
        raise ValueError(f"score predictor was trained with legacy_resampling={ckpt_meta['legacy_resampling']}, "
                         f"evaluating with data.legacy_resampling={legacy}")
    if ckpt_meta.get("data_split") not in (None, str(cfg.data.split)):
        raise ValueError(f"score predictor trained on split {ckpt_meta['data_split']!r}, evaluating {cfg.data.split!r}")

    # ---- segmentation network -------------------------------------------------------
    # The U-Net recorded in the predictor's metadata (new models); old predictors record none and
    # fall back to the newest U-Net for dataset + split (+optional dropout) in unet.checkpoint_dir.
    base_dir = os.path.join(cfg.trainer.root_dir, cfg.unet.checkpoint_dir)
    newest_unet = find_unet_checkpoint(
        base_dir,
        dataset=cfg.data.dataset,
        split=cfg.data.split,
        dropout=getattr(cfg.unet, "dropout", None),
        newest=True, legacy_resampling=legacy, seed=getattr(cfg.unet, "seed", None),
    )
    ckpt_path = resolve_recorded_unet(ckpt_meta, base_dir, newest_unet, what="score predictor")
    check_loader_version(ckpt_path, dataset=cfg.data.dataset, legacy_resampling=legacy, what="U-Net checkpoint")
    print(f"[info] U-Net: {os.path.basename(str(ckpt_path))}")
    cfg.unet.checkpoint_path = str(ckpt_path)
    unet = get_unet_module(
        cfg=cfg.unet,
        metadata=OmegaConf.to_container(cfg.unet),
        load_from_checkpoint=True,
    ).model

    # The head was trained on either pre- or post-norm swivel features.  Building the
    # wrapper with the other placement loads fine but feeds the head the wrong features,
    # so the checkpoint's own setting is authoritative.
    ckpt_placement = ckpt_meta.get("hook_placement", "pre")
    if str(getattr(cfg.model, "hook_placement", "pre")) != ckpt_placement:
        print(
            f"[warn] model.hook_placement={cfg.model.hook_placement!r} overridden by "
            f"checkpoint metadata: {ckpt_placement!r}"
        )
    cfg.model.hook_placement = ckpt_placement
    print(f"[info] score predictor hook_placement: {ckpt_placement}")

    model = get_score_prediction_module(
        data_cfg=cfg.data,
        model_cfg=cfg.model,
        unet=unet,
        metadata=OmegaConf.to_container(cfg.model),
        ckpt=str(sp_ckpt),
    ).to(device)

    model.eval()
    for param in model.parameters():
        param.requires_grad = False  # Aktivierungs Gradienten fließen weiter, nur Gewichts-Gradienten werden nicht berechnet
    wrapper = (
        model.wrapper
    )  # ScorePredictionWrapper that returns the logits from the unet

    # head BatchNorm must use running stats and dropout must stay off, otherwise mu-hat
    # depends on the composition of the adaptation batch and the objective is corrupted
    assert not wrapper.training, "wrapper must be in eval mode for TTA"

    # ---- FP/FN head (optional) ------------------------------------------------------
    fpfn_source = str(getattr(cfg.tta, "fpfn_source", "oracle")).lower()
    fpfn_head_ckpt = getattr(cfg.tta, "fpfn_head_ckpt", None)
    fpfn_head_ckpt_fn = None
    fpfn_head_name = getattr(cfg.tta, "fpfn_head_name", None)
    if fpfn_source == "head" or fpfn_head_ckpt or fpfn_head_name:
        if not fpfn_head_ckpt:
            if not fpfn_head_name:
                # pair head k with score predictor cleanHalf_k
                k = str(getattr(cfg, "ckpt_name", "")).rsplit("_", 1)[-1]
                if not k.isdigit():
                    raise ValueError("set tta.fpfn_head_name (cannot derive it from ckpt_name)")
                fpfn_head_name = f"fpfn_{k}"
            fpfn_head_ckpt = find_fpfn_head_checkpoint(
                os.path.join(cfg.trainer.root_dir, str(getattr(cfg.tta, "fpfn_head_dir", "pre-trained/v2/fpfn-heads"))),
                dataset=cfg.data.dataset, split=cfg.data.split, name=str(fpfn_head_name),
            )
        fpfn_head_ckpt_fn = getattr(cfg.tta, "fpfn_head_ckpt_fn", None)
        fpfn_head_name_fn = getattr(cfg.tta, "fpfn_head_name_fn", None)
        if fpfn_head_name_fn and not fpfn_head_ckpt_fn:
            fpfn_head_ckpt_fn = find_fpfn_head_checkpoint(
                os.path.join(cfg.trainer.root_dir, str(getattr(cfg.tta, "fpfn_head_dir", "pre-trained/v2/fpfn-heads"))),
                dataset=cfg.data.dataset, split=cfg.data.split, name=str(fpfn_head_name_fn),
            )
        loaded = []
        for path in [fpfn_head_ckpt] + ([fpfn_head_ckpt_fn] if fpfn_head_ckpt_fn else []):
            module, meta = load_fpfn_head(str(path), cfg.data, unet, device)
            if meta.get("data_split") not in (None, str(cfg.data.split)):
                raise ValueError(f"FP/FN head trained on split {meta['data_split']!r}, "
                                 f"evaluating {cfg.data.split!r}")
            check_loader_version(path, dataset=cfg.data.dataset, legacy_resampling=legacy, what="FP/FN head")
            head_unet = os.path.basename(str(meta.get("unet_checkpoint", "")))
            if head_unet and head_unet != os.path.basename(str(ckpt_path)):
                # the head reads the U-Net's features: another U-Net gives it features it never saw
                raise ValueError(f"FP/FN head was trained on U-Net {head_unet}, but the score predictor's "
                                 f"U-Net is {os.path.basename(str(ckpt_path))}")
            loaded.append((module, meta))
        fpfn_module, fpfn_meta = loaded[0]
        attach_fpfn_head(wrapper, fpfn_module, loaded[1][0] if len(loaded) > 1 else None)
        fpfn_count_target = str(fpfn_meta.get("count_target", "hard"))
        print(f"[info] FP/FN head: {os.path.basename(str(fpfn_head_ckpt))}"
              + (f" (FP) + {os.path.basename(str(fpfn_head_ckpt_fn))} (FN)" if fpfn_head_ckpt_fn else "")
              + f" (source={fpfn_source})")
    has_fpfn_head = FPFN_HEAD in wrapper.extra_heads
    if not has_fpfn_head:
        fpfn_count_target = None

    # ---- latent adapters ------------------------------------------------------------
    sites = resolve_swivels(
        model=wrapper.model, indices=cfg_tta.adapt_sites
    )  # adapt_sites = [0, 17]

    placement = str(getattr(cfg_tta, "placement", "post"))
    adapt_logits = bool(getattr(cfg_tta, "adapt_logits", False))
    logit_lr = getattr(cfg_tta, "logit_lr", None)
    logit_lr = None if logit_lr is None else float(logit_lr)
    adapters, handles = attach_latent_adapters(
        wrapper,
        sites,
        max_batch=int(cfg.data.batch_size),
        input_shape=OmegaConf.to_object(cfg.data.input_shape),
        device=device,
        placement=placement,
        adapt_logits=adapt_logits,
    )
    logit_adapter = adapters[-1] if adapt_logits else None
    if not adapters:
        raise ValueError("nothing to adapt: tta.adapt_sites is empty and tta.adapt_logits is off")
    check_head_reads_adapted(wrapper, adapters, placement,
                             OmegaConf.to_object(cfg.data.input_shape), device)
    objective = str(getattr(cfg_tta, "objective", "mu"))
    kappa_weight = float(getattr(cfg_tta, "kappa_weight", 0.0))
    kappa_objective = str(getattr(cfg_tta, "kappa_objective", "sigma"))
    size_weight = float(getattr(cfg_tta, "size_weight", 0.0))
    size_noise = float(getattr(cfg_tta, "size_noise", 0.0))
    size_noise_seed = int(getattr(cfg_tta, "size_noise_seed", 0))
    size_gen = torch.Generator()
    fpfn_weight = float(getattr(cfg_tta, "fpfn_weight", 0.0))
    fpfn_form = str(getattr(cfg_tta, "fpfn_form", "separate"))
    fpfn_fn_weight = float(getattr(cfg_tta, "fpfn_fn_weight", 1.0))
    pseudo_mode = str(getattr(cfg_tta, "pseudo_mode", "recall")).lower()
    pseudo_level = float(getattr(cfg_tta, "pseudo_level", 1.0))
    pseudo_cell = int(getattr(cfg_tta, "pseudo_cell", 16))
    pseudo_seed = int(getattr(cfg_tta, "pseudo_seed", 0))
    pseudo_gen = torch.Generator()
    use_pseudo = fpfn_source == "pseudo"
    thr_cfg = getattr(cfg_tta, "threshold_oracle", None) or {}
    thr_shifts = threshold_grid(
        thr_cfg.get("min", -16.0), thr_cfg.get("max", 16.0), thr_cfg.get("num", 321)
    )
    n_examples = int(getattr(cfg_tta, "n_examples", 6))
    example_indices = getattr(cfg_tta, "example_indices", None)
    examples_only = bool(getattr(cfg_tta, "examples_only", False))
    if examples_only and not example_indices:
        raise ValueError("tta.examples_only needs tta.example_indices")
    max_batches = getattr(cfg, "max_batches", None)
    print(f"[info] adapting sites: {sites} (placement={placement})")
    if adapt_logits:
        print(f"[info] + logit affine ({LOGITS_SITE}), lr={logit_lr if logit_lr is not None else cfg_tta.lr}")
    print(
        f"[info] objective={objective}"
        + (f" + {kappa_weight} * uncertainty[{kappa_objective}]" if kappa_weight else "")
        + (f" - {size_weight} * size error (noise {size_noise})" if size_weight else "")
        + (f" - {fpfn_weight} * "
           + (f"log(1+FP+{fpfn_fn_weight}*FN)" if fpfn_form == "joint"
              else f"(log(1+FP) + log(1+{fpfn_fn_weight}*FN))")
           + {"head": " [head]", "pseudo": f" [pseudo {pseudo_mode} {pseudo_level}]"}.get(fpfn_source, " [oracle]")
           if fpfn_weight else "")
    )
    if objective == "oracle-dice":
        print("[warn] ORACLE run: the adaptation objective uses ground-truth labels "
              "and is NOT a deployable method -- upper bound only.")
    if size_weight:
        print("[warn] SIZE ORACLE run: the size target uses the true FP/FN counts "
              "(ground-truth labels) -- not a deployable method.")
    if fpfn_weight and fpfn_source == "oracle":
        print("[warn] FP/FN ORACLE run: the true FP/FN of every step enter the objective "
              "(ground-truth labels) -- not a deployable method.")
    if fpfn_weight and use_pseudo:
        print(f"[warn] PSEUDO-LABEL ORACLE run: FP/FN against a corrupted GT "
              f"(mode={pseudo_mode}, level={pseudo_level}) -- uses labels, not deployable.")
    if fpfn_weight and fpfn_source == "head":
        print("[info] FP/FN HEAD run: FP/FN predicted by the head enter the objective (label-free)")

    # ---- evaluate -------------------------------------------------------------------
    results: Dict[str, Dict] = {}
    for domain, loader in datamodule.test_dataloader().items():
        if (
            not getattr(cfg, "include_train", False) and "_train" in domain
        ):  # use only val and test domain
            continue
        if examples_only and not domain.endswith("_test"):  # indices refer to the test domain
            continue
        print(f"\n=== domain {domain} (n={len(loader.dataset)}) ===")

        n_eval = len(loader.dataset)
        if max_batches is not None:
            n_eval = min(n_eval, int(max_batches) * int(loader.batch_size))
        if example_indices:
            example_idx = {int(i) for i in example_indices if 0 <= int(i) < n_eval}
        else:
            example_idx = set(
                torch.linspace(0, n_eval - 1, min(n_examples, n_eval)).round().long().tolist()
            ) if n_examples > 0 else set()
        examples: Dict[str, List[torch.Tensor]] = {
            k: []
            for k in ("index", "image", "target", "pred_before", "pred_best",
                      "pred_final", "pred_threshold")
        }
        thr_dice, thr_shift, thr_scores = [], [], []
        # same noise draws for every predictor / run: reseed per domain
        size_gen.manual_seed(size_noise_seed)
        pseudo_gen.manual_seed(pseudo_seed)
        logit_log_gamma, logit_beta = [], []
        offset = 0

        rows: Dict[str, List[torch.Tensor]] = {
            k: []
            for k in (
                "dice_before",
                "dice_after",
                "mu_before",
                "mu_after",
                "kappa_before",
                "kappa_after",
                "sigma_before",
                "sigma_after",
                "logit_drift",
                # per image, summed over foreground classes; hard masks vs. labels
                "fp_before",
                "fn_before",
                "fp_after",
                "fn_after",
                "size_gt",
                "size_before",
                "size_after",
                "size_target",
            )
        }
        if has_fpfn_head:  # head prediction for the un-adapted mask, sum over fg classes
            rows["fp_pred_before"], rows["fn_pred_before"] = [], []
        if use_pseudo:  # quality of the pseudo label map against the true labels
            rows["pseudo_dice"], rows["pseudo_fp"], rows["pseudo_fn"] = [], [], []
            examples["pseudo_target"] = []
        fp_pseudo_steps, fn_pseudo_steps = [], []
        size_eps = []
        traces, steps_taken = [], []
        # per-image trajectories: one [B, S] matrix per batch, concatenated below
        dice_steps, mu_steps = [], []
        kappa_steps, sigma_steps, soft_dice_steps, drift_steps = [], [], [], []
        soft_size_steps, hard_size_steps, size_loss_steps = [], [], []
        fp_soft_steps, fn_soft_steps = [], []
        fp_pred_steps, fn_pred_steps = [], []
        fp_hard_steps, fn_hard_steps = [], []

        for batch_idx, batch in enumerate(tqdm(loader, desc=domain)):
            if max_batches is not None and batch_idx >= int(max_batches):
                break
            B = batch["input"].size(0)
            if examples_only and not any(offset <= i < offset + B for i in example_idx):
                offset += B
                continue
            x = batch["input"].to(device).float()
            t = batch["target"].to(device).long()
            t[t == -1] = 0
            score_fn = make_score_fn(t, num_classes, metric_type)
            # differentiable true Dice: the ascent objective when objective='oracle-dice',
            # a per-step diagnostic otherwise (it never enters the mu objective).
            oracle_fn = make_soft_dice_fn(t, num_classes)

            # un-adapted reference (adapters at identity)
            reset_adapters(adapters)
            with torch.no_grad():
                logits0 = wrapper(x)
                pred0 = wrapper.prediction
            mu0 = pred0[:, 0, 0].detach().cpu()
            kappa0 = pred0[:, 0, 1].detach().cpu()
            rows["dice_before"].append(score_fn(logits0).cpu())
            rows["mu_before"].append(mu0)
            rows["kappa_before"].append(kappa0)
            rows["sigma_before"].append((mu0 * (1 - mu0) / (kappa0 + 1)).sqrt())
            if has_fpfn_head:
                c0 = torch.expm1(wrapper.extra_predictions[FPFN_HEAD].float().clamp_min(0))
                rows["fp_pred_before"].append(c0[..., 0].sum(1).cpu())
                rows["fn_pred_before"].append(c0[..., 1].sum(1).cpu())
            # size ORACLE target (labels); computed in every run, used only if size_weight > 0
            size = make_size_target(logits0, t, num_classes, size_noise, size_gen)
            rows["fp_before"].append(size["fp"].sum(1))
            rows["fn_before"].append(size["fn"].sum(1))
            rows["size_gt"].append(size["gt_size"].sum(1))
            rows["size_before"].append(size["pred_size"].sum(1))
            rows["size_target"].append(size["target"].sum(1).cpu())
            size_eps.append(size["eps"])

            # PSEUDO-LABEL oracle: corrupted label map, fixed for the whole run (labels!)
            pseudo_fpfn_fn, g_hat = None, None
            if use_pseudo:
                g_hat = make_pseudo_target(logits0, t, pseudo_mode, pseudo_level,
                                           pseudo_cell, pseudo_gen)
                pseudo_fpfn_fn = make_fpfn_fn(g_hat, num_classes)
                pfp, pfn, psz, gsz = fp_fn_counts(g_hat, t, num_classes)
                pfp, pfn, psz, gsz = (v.sum(1).cpu() for v in (pfp, pfn, psz, gsz))
                den = psz + gsz
                rows["pseudo_dice"].append(torch.where(
                    den > 0, 2 * (psz - pfp) / den.clamp_min(1), torch.ones_like(den)))
                rows["pseudo_fp"].append(pfp)
                rows["pseudo_fn"].append(pfn)

            # ORACLE: best Dice by moving only the final threshold of the UN-adapted logits
            thr = threshold_oracle(logits0, score_fn, thr_shifts)
            thr_dice.append(thr["dice"].cpu())
            thr_shift.append(thr["shift"].cpu())
            if thr["scores"] is not None:
                thr_scores.append(thr["scores"].cpu())

            out = run_latent_tta(
                wrapper,
                adapters,
                x,
                lr=cfg_tta.lr,
                max_steps=cfg_tta.max_steps,
                stop_rule=str(cfg_tta.stop_rule),
                delta_mu_target=cfg_tta.delta_mu_target,
                fg_drift_tol=cfg_tta.fg_drift_tol,
                prox_weight=cfg_tta.prox_weight,
                max_log_gamma=cfg_tta.max_log_gamma,
                max_beta=cfg_tta.max_beta,
                reset=True,
                score_fn=score_fn,
                objective=objective,
                oracle_fn=oracle_fn,
                kappa_weight=kappa_weight,
                kappa_objective=kappa_objective,
                size_weight=size_weight,
                size_target=size["target"],
                fpfn_weight=fpfn_weight,
                fpfn_fn=make_fpfn_fn(t, num_classes),
                fpfn_form=fpfn_form,
                fpfn_fn_weight=fpfn_fn_weight,
                fpfn_source=fpfn_source,
                hard_fpfn_fn=make_hard_fpfn_fn(t, num_classes),
                pseudo_fpfn_fn=pseudo_fpfn_fn,
                logit_lr=logit_lr,
            )
            B = x.size(0)
            if logit_adapter is not None:
                lg, lb = logit_adapter.export_rows(slice(0, B))
                logit_log_gamma.append(lg.flatten(1).cpu())
                logit_beta.append(lb.flatten(1).cpu())

            local = [i - offset for i in sorted(example_idx) if offset <= i < offset + B]
            if local:
                sel = torch.tensor(local, device=x.device)
                examples["index"].append(torch.tensor(local) + offset)
                examples["image"].append(x[sel, 0].half().cpu())
                examples["target"].append(t.view(B, -1, *t.shape[-2:])[sel, 0].to(torch.uint8).cpu())
                examples["pred_before"].append(hard_labels(logits0[sel]).cpu())
                examples["pred_best"].append(out["best_pred"][sel, 0].cpu())
                examples["pred_final"].append(hard_labels(out["logits"][sel]).cpu())
                examples["pred_threshold"].append(thr["pred"][sel].cpu())
                if use_pseudo:
                    examples["pseudo_target"].append(g_hat[sel].to(torch.uint8).cpu())
            offset += B

            traces.append(out["trace"])
            steps_taken.append(out["steps_taken"])
            dice_steps.append(out["per_step"]["true_score"])
            mu_steps.append(out["per_step"]["mu"])
            kappa_steps.append(out["per_step"]["kappa"])
            sigma_steps.append(out["per_step"]["sigma"])
            drift_steps.append(out["per_step"]["logit_drift"])
            if "soft_dice" in out["per_step"]:
                soft_dice_steps.append(out["per_step"]["soft_dice"])
            soft_size_steps.append(out["per_step"]["soft_size"])
            hard_size_steps.append(out["per_step"]["hard_size"])
            size_loss_steps.append(out["per_step"]["size_loss"])
            fp_soft_steps.append(out["per_step"]["fp_soft"])
            fn_soft_steps.append(out["per_step"]["fn_soft"])
            fp_hard_steps.append(out["per_step"]["fp_hard"])
            fn_hard_steps.append(out["per_step"]["fn_hard"])
            if has_fpfn_head:
                fp_pred_steps.append(out["per_step"]["fp_pred"])
                fn_pred_steps.append(out["per_step"]["fn_pred"])
            if use_pseudo:
                fp_pseudo_steps.append(out["per_step"]["fp_pseudo"])
                fn_pseudo_steps.append(out["per_step"]["fn_pseudo"])

            mu1 = out["prediction"][:, 0, 0].cpu()
            kappa1 = out["prediction"][:, 0, 1].cpu()
            rows["dice_after"].append(score_fn(out["logits"]).cpu())
            rows["mu_after"].append(mu1)
            rows["kappa_after"].append(kappa1)
            rows["sigma_after"].append((mu1 * (1 - mu1) / (kappa1 + 1)).sqrt())
            rows["logit_drift"].append(out["per_step"]["logit_drift"][:, -1])
            fp1, fn1, p1, _ = fp_fn_counts(hard_labels(out["logits"]), t, num_classes)
            rows["fp_after"].append(fp1.sum(1).cpu())
            rows["fn_after"].append(fn1.sum(1).cpu())
            rows["size_after"].append(p1.sum(1).cpu())

        cat = {k: torch.cat(v) for k, v in rows.items()}
        d_before, d_after = (
            cat["dice_before"].mean().item(),
            cat["dice_after"].mean().item(),
        )
        print(
            f"  Dice  {d_before:.4f} -> {d_after:.4f}   (delta {d_after - d_before:+.4f})"
        )
        print(f'  mu    {cat["mu_before"].mean():.4f} -> {cat["mu_after"].mean():.4f}')
        print(
            f'  kappa {cat["kappa_before"].mean():.1f} -> {cat["kappa_after"].mean():.1f}'
            f'   sigma {cat["sigma_before"].mean():.4f} -> {cat["sigma_after"].mean():.4f}'
        )
        # placement diagnostic: a pre-norm affine is annihilated by the InstanceNorm, so
        # the logits (and hence the Dice) cannot move no matter how far mu-hat climbs.
        print(f'  logit drift (mean |logits - logits_0|): {cat["logit_drift"].mean():.6f}')
        if steps_taken:
            print(f"  steps mean {sum(steps_taken)/len(steps_taken):.1f}")
        # over- vs. under-segmentation (hard masks, labels): mean pixels per image
        print(
            f'  FP {cat["fp_before"].mean():.0f} -> {cat["fp_after"].mean():.0f}'
            f'   FN {cat["fn_before"].mean():.0f} -> {cat["fn_after"].mean():.0f}'
            f'   |P| {cat["size_before"].mean():.0f} -> {cat["size_after"].mean():.0f}'
            f'   (|G| {cat["size_gt"].mean():.0f})'
        )
        if has_fpfn_head:
            # head vs. the true counts it was trained on, un-adapted mask (log space)
            lp = lambda a, b: torch.log1p(a + b)
            tr = (
                (cat["fp_before"], cat["fn_before"]) if fpfn_count_target == "hard"
                else (torch.cat([c[:, 0] for c in fp_soft_steps]), torch.cat([c[:, 0] for c in fn_soft_steps]))
            )
            pr = cat["fp_pred_before"], cat["fn_pred_before"]
            r = torch.corrcoef(torch.stack([lp(*pr), lp(*tr)]))[0, 1]
            print(
                f'  FP/FN head (before TTA, {fpfn_count_target} counts): FP_hat {pr[0].mean():.0f} vs FP {tr[0].mean():.0f}'
                f'   FN_hat {pr[1].mean():.0f} vs FN {tr[1].mean():.0f}'
                f'   r(log(1+FP+FN)) {r:.3f}'
            )
        if use_pseudo:
            print(
                f'  pseudo labels ({pseudo_mode} {pseudo_level}): Dice(g_hat, G) '
                f'{cat["pseudo_dice"].mean():.4f} (P_0: {cat["dice_before"].mean():.4f})'
                f'   FP {cat["pseudo_fp"].mean():.0f}   FN {cat["pseudo_fn"].mean():.0f}'
            )
        if size_weight:
            rel = lambda s: ((s - cat["size_target"]).abs() / cat["size_target"].clamp_min(1)).median()
            print(
                f'  size target G_hat {cat["size_target"].mean():.0f}; median |P - G_hat| / G_hat '
                f'{rel(cat["size_before"]):.3f} -> {rel(cat["size_after"]):.3f}'
            )

        # kappa credible bounds of the CURRENT (un-adapted) predictions, and after TTA
        bounds_before = interval_report(
            cat["mu_before"], cat["kappa_before"], cat["dice_before"]
        )
        bounds_after = interval_report(
            cat["mu_after"], cat["kappa_after"], cat["dice_after"]
        )
        print(format_interval_report(bounds_before, "  [kappa bounds | before TTA]"))
        print(format_interval_report(bounds_after, "  [kappa bounds | after TTA]"))

        # [N, S]: row = image (same order as dice_before), column k = after k ascent steps
        dice_per_step = concat_per_step(dice_steps)
        mu_per_step = concat_per_step(mu_steps)
        kappa_per_step = concat_per_step(kappa_steps)
        sigma_per_step = concat_per_step(sigma_steps)
        drift_per_step = concat_per_step(drift_steps)
        soft_dice_per_step = (
            concat_per_step(soft_dice_steps) if soft_dice_steps else torch.empty(0)
        )
        soft_size_per_step = concat_per_step(soft_size_steps)
        hard_size_per_step = concat_per_step(hard_size_steps)
        size_loss_per_step = concat_per_step(size_loss_steps)
        fp_soft_per_step = concat_per_step(fp_soft_steps)
        fn_soft_per_step = concat_per_step(fn_soft_steps)
        assert dice_per_step.shape[0] == cat["dice_before"].numel(), (
            f"per-step matrix has {dice_per_step.shape[0]} rows but "
            f"{cat['dice_before'].numel()} images were evaluated"
        )

        # ORACLE read-out: the best step is picked using the true Dice, so it needs labels
        # and is NOT deployable. It measures what perfect stopping would be worth, i.e. the
        # headroom a label-free rule in `should_stop` is competing for.
        finite = torch.nan_to_num(dice_per_step, nan=float("-inf"))
        best_step = finite.argmax(dim=1)
        best_dice = finite.gather(1, best_step[:, None]).squeeze(1)
        print(
            f"  oracle {best_dice.mean().item():.4f} @ mean step "
            f"{best_step.float().mean().item():.1f} "
            f"(median {int(best_step.median().item())}, "
            f"{int((best_step == dice_per_step.shape[1] - 1).sum())}/{len(best_step)} "
            f"peak at the last step)"
        )
        print(
            f"  per-image delta: {int((cat['dice_after'] > cat['dice_before']).sum())}"
            f"/{len(best_dice)} improved"
        )

        # threshold oracle: per image, and one threshold shared by the whole domain
        thr_dice_all = torch.cat(thr_dice)
        thr_shift_all = torch.cat(thr_shift)
        thr_scores_all = torch.cat(thr_scores) if thr_scores else None
        thr_global_shift, thr_global_dice = None, None
        if thr_scores_all is not None:
            g = int(thr_scores_all.mean(0).argmax())
            thr_global_shift = float(thr_shifts[g])
            thr_global_dice = thr_scores_all[:, g]
        print(
            f"  threshold oracle (per image) {thr_dice_all.mean().item():.4f}"
            + (
                f"   | one threshold for the domain: t={thr_global_shift:+.2f} "
                f"(p={torch.sigmoid(torch.tensor(thr_global_shift)).item():.3f}) "
                f"-> {thr_global_dice.mean().item():.4f}"
                if thr_global_dice is not None else ""
            )
        )
        print(
            f"  best TTA step beats threshold oracle on "
            f"{int((best_dice > thr_dice_all + 1e-6).sum())}/{len(best_dice)} images, "
            f"final TTA on {int((cat['dice_after'] > thr_dice_all + 1e-6).sum())}/{len(best_dice)}"
        )
        if logit_log_gamma:
            lg_all, lb_all = torch.cat(logit_log_gamma), torch.cat(logit_beta)
            msg = f"  logit affine (final): gamma {lg_all.exp().mean():.3f}, beta {lb_all.mean():+.3f}"
            if lg_all.shape[1] == 1:
                implied = -lb_all[:, 0] * torch.exp(-lg_all[:, 0])
                msg += (
                    f", implied threshold {implied.mean():+.3f} "
                    f"(oracle per image {thr_shift_all[:, 0].mean():+.3f})"
                )
            print(msg)

        results[domain] = {
            **{k: v for k, v in cat.items()},
            "delta_dice": d_after - d_before,
            "dice_per_step": dice_per_step,
            "mu_per_step": mu_per_step,
            "kappa_per_step": kappa_per_step,
            "sigma_per_step": sigma_per_step,
            "logit_drift_per_step": drift_per_step,
            "soft_dice_per_step": soft_dice_per_step,
            "soft_size_per_step": soft_size_per_step,    # [N, S] sum(p) over fg classes
            "hard_size_per_step": hard_size_per_step,    # [N, S] fg pixel count
            "size_loss_per_step": size_loss_per_step,    # [N, S] log-size error vs. G_hat
            "fp_soft_per_step": fp_soft_per_step,        # [N, S] true soft FP, sum over fg classes
            "fn_soft_per_step": fn_soft_per_step,        # [N, S] true soft FN
            "fp_pred_per_step": concat_per_step(fp_pred_steps) if fp_pred_steps else torch.empty(0),  # [N, S] FP/FN head
            "fn_pred_per_step": concat_per_step(fn_pred_steps) if fn_pred_steps else torch.empty(0),
            "fp_hard_per_step": concat_per_step(fp_hard_steps),  # [N, S] true hard FP
            "fn_hard_per_step": concat_per_step(fn_hard_steps),  # [N, S] true hard FN
            "fp_pseudo_per_step": concat_per_step(fp_pseudo_steps) if fp_pseudo_steps else torch.empty(0),  # [N, S] vs g_hat
            "fn_pseudo_per_step": concat_per_step(fn_pseudo_steps) if fn_pseudo_steps else torch.empty(0),
            "pseudo_mode": pseudo_mode if use_pseudo else None,
            "pseudo_level": pseudo_level if use_pseudo else None,
            "pseudo_cell": pseudo_cell if use_pseudo else None,
            "pseudo_seed": pseudo_seed if use_pseudo else None,
            "fpfn_source": fpfn_source,
            "fpfn_count_target": fpfn_count_target,              # what the head predicts
            "size_eps": torch.cat(size_eps),             # [N, C-1, 2] noise (fp, fn)
            "best_step": best_step,
            "best_dice": best_dice,
            "traces": traces,
            "steps_taken": steps_taken,
            "sites": sites,
            "objective": objective,
            "placement": placement,
            "kappa_weight": kappa_weight,
            "kappa_objective": kappa_objective,
            "size_weight": size_weight,
            "size_noise": size_noise,
            "size_noise_seed": size_noise_seed,
            "fpfn_weight": fpfn_weight,
            "fpfn_form": fpfn_form,
            "fpfn_fn_weight": fpfn_fn_weight,
            "bounds_before": bounds_before,
            "bounds_after": bounds_after,
            # threshold oracle on the un-adapted logits (labels!)
            "thr_grid": thr_shifts,
            "thr_scores": thr_scores_all,          # [N, T] binary only, columns = thr_grid
            "thr_oracle_dice": thr_dice_all,       # [N]
            "thr_oracle_shift": thr_shift_all,     # [N, 1] threshold | [N, C] class biases
            "thr_global_shift": thr_global_shift,  # float | None
            "thr_global_dice": thr_global_dice,    # [N] | None
            "adapt_logits": adapt_logits,
            "logit_log_gamma": torch.cat(logit_log_gamma) if logit_log_gamma else None,  # [N, C]
            "logit_beta": torch.cat(logit_beta) if logit_beta else None,                 # [N, C]
            # snapshots for qualitative comparison; `index` rows into the [N, ...] entries
            "examples": {
                k: (torch.cat(v) if v else torch.empty(0)) for k, v in examples.items()
            },
        }

    for h in handles:
        h.remove()

    # ---- save -----------------------------------------------------------------------
    model_name = os.path.basename(str(sp_ckpt)).replace("0.", "0-").split(".ckpt")[0]
    save_dir = os.path.join(
        cfg.trainer.root_dir,
        results_subdir(cfg.data),
        str(getattr(cfg.trainer, "result_dir", "latent_tta")),
        model_name,
    )
    os.makedirs(save_dir, exist_ok=True)
    packaged = {
        "metadata": {
            "data": OmegaConf.to_container(cfg.data),
            "unet": OmegaConf.to_container(cfg.unet),
            "model": OmegaConf.to_container(cfg.model),
            "tta": OmegaConf.to_container(cfg.tta),
            "score_predictor_ckpt": str(sp_ckpt),
            "unet_ckpt": str(ckpt_path),
            "fpfn_head_ckpt": str(fpfn_head_ckpt) if has_fpfn_head else None,
            "fpfn_head_ckpt_fn": str(fpfn_head_ckpt_fn) if has_fpfn_head and fpfn_head_ckpt_fn else None,
        },
        "evaluation": results,
    }
    out_path = os.path.join(save_dir, "latent_tta.pkl")
    with open(out_path, "wb") as f:
        pkl.dump(packaged, f)
    print(f"\nSaved to {out_path}")

    # the per-image rows of an examples_only run cover the selected batches only, so the
    # dataset indices of the snapshots do not address them
    if bool(getattr(cfg_tta, "plot", True)) and not examples_only:
        paths = plot_all(packaged, os.path.join(save_dir, "plots"))
        print(f"Wrote {len(paths)} plots to {os.path.join(save_dir, 'plots')}")


if __name__ == "__main__":
    main()
