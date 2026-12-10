"""Error-map head: predicts per pixel whether the U-Net mask is right, a false positive or a
false negative, and corrects the mask with it (meeting 2026-11-22).

Output
------
[B, 3, H, W] logits over the classes (right, FP, FN) at the U-Net's output resolution.  The
U-Net's own hard mask M = (logits > 0) fixes which error is possible at a pixel: inside M only
right / FP, outside M only right / FN (FN means "U-Net said background").  The impossible class
is masked to a large negative logit before the softmax (`mask_impossible`), so its probability
is exactly 0 -- at training AND test time, because M comes from the U-Net, not from the label.
Per pixel this is one flip probability q = q_FP + q_FN (one of them is 0).

Corrected segmentation:  g_hat = M XOR (q > tau)   (soft: M (1 - q_FP) + (1 - M) q_FN).
Predicted counts (comparable to the scalar FP/FN heads): FP_hat = sum q_FP, FN_hat = sum q_FN.

Architecture
------------
Same inputs as the score predictor and the FP/FN heads (`first-embedding-last`, pre-norm:
layer 0, layer 17, logits) and the same `IterativeFeatureFuser` (-> 64 x 96 x 96).  Instead of
ResNet + pooling + MLP (which reduce the image to one vector), a small decoder keeps the
spatial map: BatchNorm + residual conv blocks at 96^2, then per finer input (layer 0 at 192^2,
logits at 384^2) bilinear upsampling x2, a 1x1-conv + BN projection of that input as skip
connection, a fusing 3x3 conv and residual blocks; finally a 1x1 conv to 3 classes.  BatchNorm
on the fused map and on every skip replaces the x / 1000 of the ResNet backbone (the pre-norm
features are large).  The U-Net is frozen; only the head is trained.

Loss (per image, mean over images)
----------------------------------
    L = weighted CE(classes)  +  dice_weight * (1 - softDice(g_hat_soft, g))
Class weights (right 1, FP `ce_weight_fp`, FN `ce_weight_fn`): square root of the inverse
frequency of the error class in its region on the clean training images of 3T->1.5T (FP 7.5 %
of the pixels inside M -> ~3.5, FN 0.19 % of the pixels outside M -> ~23).  A weight w moves
the optimal flip threshold to q > 1 / (1 + w), i.e. the weighted CE alone over-corrects; the
Dice term on g_hat counteracts that and weights every image equally (like the evaluation).
Variant A: dice_weight = 1.  Variant B: dice_weight = 0, the flip threshold tau is chosen on the
validation set afterwards (evaluation stores the Dice of g_hat for a grid of thresholds).

Adversary
---------
`gt_frac` as for the FP/FN head (`GtFracSearchMixin` in model/fpfn_head.py): every clean image
is moved along a d_fp + b d_fn with the head's directions d_fp = +d log(1 + FP_hat) / dx and
d_fn = +d log(1 + FN_hat) / dx, a / b searched per image until the U-Net's hard mask has gained
5 % |G| FP and 5 % |G| FN (netto); the moved images are trained on in the next step with their
true error maps.  Training schedule, LR scheduler (ReduceLROnPlateau on val_loss) and
checkpointing as for the score predictor / FP/FN heads.
"""
from __future__ import annotations

import math
from math import log2
from typing import Dict, List, Optional, Sequence

import lightning as L
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import Tensor, nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau, LambdaLR

import sys
sys.path.append('../')
from utils import find_shapes_for_swivels
from losses import fp_fn_counts
from model.score_adapter import (
    IterativeFeatureFuser,
    ScorePredictionAdapter,
    ScorePredictionWrapper,
    resolve_score_swivels,
)
from model.fpfn_head import GtFracSearchMixin, hard_mask, hard_dice, LR_MONITORS


LOGIT_KEY = 'model.2.0.adn.N'     # ScorePredictionWrapper puts the logits under this key
RIGHT, FP, FN = 0, 1, 2
CLASS_NAMES = ('right', 'fp', 'fn')
NEG = -1e4                        # logit of the impossible class (float32)
N_BINS = 100                      # score histograms for precision-recall curves
DEFAULT_THRESHOLDS = tuple(round(0.05 * i, 2) for i in range(1, 20))   # 0.05 ... 0.95


# --------------------------------------------------------------------------------------
# network
# --------------------------------------------------------------------------------------

class ResBlock(nn.Module):
    """y = ReLU(x + BN(conv(ReLU(BN(conv(x))))))  -- keeps resolution and channels."""

    def __init__(self, ch: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.act(x + self.body(x))


def mask_impossible(out: Tensor, logits: Tensor) -> Tensor:
    """Set the impossible class to NEG: FN inside the U-Net mask, FP outside.  float32."""
    m = hard_mask(logits.detach()).bool()                      # [B, 1, H, W]
    out = out.float()
    fp = torch.where(m[:, 0], out[:, FP], torch.full_like(out[:, FP], NEG))
    fn = torch.where(m[:, 0], torch.full_like(out[:, FN], NEG), out[:, FN])
    return torch.stack([out[:, RIGHT], fp, fn], dim=1)


class ErrorMapHead(nn.Module):
    """Feature fuser (as `PredictionHead`) + U-Net-like decoder -> [B, 3, H, W] masked logits."""

    def __init__(self, output_shapes: Dict[str, Sequence[int]], logit_key: str = LOGIT_KEY,
                 coarse_blocks: int = 4, fine_blocks: int = 2, min_channels: int = 16,
                 right_bias: float = 4.0):
        super().__init__()
        if logit_key not in output_shapes:
            raise ValueError(f'logits ({logit_key}) must be among the swivels {list(output_shapes)}')
        self.logit_key = logit_key
        # same ordering / fuser construction as PredictionHead (descending resolution)
        names = sorted(output_shapes, key=lambda k: (-output_shapes[k][2], output_shapes[k][1]))
        in_channels = {k: output_shapes[k][1] for k in output_shapes}
        num_blocks = {names[i]: int(log2(output_shapes[names[i]][2] / output_shapes[names[i + 1]][2]))
                      for i in range(len(names) - 1)}
        num_blocks[names[-1]] = 0
        self.feature_fuser = IterativeFeatureFuser(names=names, in_channels=dict(in_channels),
                                                   num_blocks=num_blocks, spatial_dims=2)
        self.names = [n.replace('.', '-') for n in names]
        sizes = [int(output_shapes[n][2]) for n in names]
        if output_shapes[logit_key][2] != sizes[0]:
            raise ValueError('the logits must be the finest swivel (output resolution)')

        k = len(names) - 1
        ch = [0] * (k + 1)
        ch[k] = int(in_channels[names[k]])
        for i in range(k - 1, -1, -1):
            ch[i] = max(min_channels, ch[i + 1] // 2)
        self.channels = ch

        self.in_norm = nn.BatchNorm2d(ch[k])
        self.coarse = nn.Sequential(*[ResBlock(ch[k]) for _ in range(coarse_blocks)])
        self.up, self.skip, self.fuse, self.res = (nn.ModuleList() for _ in range(4))
        for i in range(k - 1, -1, -1):
            scale = sizes[i] // sizes[i + 1]
            self.up.append(nn.Sequential(
                nn.Upsample(scale_factor=scale, mode='bilinear', align_corners=False),
                nn.Conv2d(ch[i + 1], ch[i], 3, padding=1, bias=False), nn.BatchNorm2d(ch[i]), nn.ReLU(inplace=True),
            ))
            self.skip.append(nn.Sequential(
                nn.Conv2d(int(in_channels[names[i]]), ch[i], 1, bias=False), nn.BatchNorm2d(ch[i]),
            ))
            self.fuse.append(nn.Sequential(
                nn.Conv2d(2 * ch[i], ch[i], 3, padding=1, bias=False), nn.BatchNorm2d(ch[i]), nn.ReLU(inplace=True),
            ))
            self.res.append(nn.Sequential(*[ResBlock(ch[i]) for _ in range(fine_blocks)]))
        self.out_conv = nn.Conv2d(ch[0], 3, 1)
        # start near "everything right" (q_err ~ sigmoid(-4) ~ 2 %) instead of q = 1/2
        with torch.no_grad():
            self.out_conv.bias.zero_()
            self.out_conv.bias[RIGHT] = right_bias

    def forward(self, feats: dict) -> Tensor:
        feats = dict(feats)                       # the fuser re-keys its input in place
        logits = feats[self.logit_key]
        raw = {key.replace('.', '-'): v for key, v in feats.items()}
        x = self.coarse(self.in_norm(self.feature_fuser(feats)))
        k = len(self.names) - 1
        for j, i in enumerate(range(k - 1, -1, -1)):
            x = self.up[j](x)
            x = self.fuse[j](torch.cat([x, self.skip[j](raw[self.names[i]])], dim=1))
            x = self.res[j](x)
        return mask_impossible(self.out_conv(x), logits)


# --------------------------------------------------------------------------------------
# targets, losses, corrected masks
# --------------------------------------------------------------------------------------

def _mask_and_label(logits: Tensor, target: Tensor):
    """(M, g): U-Net hard mask and label, bool [B, H, W]."""
    b = logits.shape[0]
    m = hard_mask(logits.detach()).bool().reshape(b, *logits.shape[2:])
    g = (target.reshape(b, *logits.shape[2:]) == 1)
    return m, g


@torch.no_grad()
def error_classes(logits: Tensor, target: Tensor) -> Tensor:
    """[B, H, W] long: 0 right, 1 FP (M and not g), 2 FN (not M and g)."""
    m, g = _mask_and_label(logits, target)
    cls = torch.zeros_like(m, dtype=torch.long)
    cls[m & ~g] = FP
    cls[~m & g] = FN
    return cls


def class_probs(pred: Tensor) -> Tensor:
    return torch.softmax(pred.float(), dim=1)


def soft_corrected(q: Tensor, m: Tensor) -> Tensor:
    """Soft g_hat = M (1 - q_FP) + (1 - M) q_FN, [B, H, W]."""
    mf = m.float()
    return mf * (1 - q[:, FP]) + (1 - mf) * q[:, FN]


def corrected_mask(q: Tensor, m: Tensor, tau: float = 0.5) -> Tensor:
    """Hard g_hat = M XOR (q_FP + q_FN > tau), bool [B, H, W]."""
    return m ^ ((q[:, FP] + q[:, FN]) > tau)


def binary_dice(a: Tensor, b: Tensor) -> Tensor:
    """Hard Dice per image [B] (both empty -> 1)."""
    a, b = a.flatten(1).float(), b.flatten(1).float()
    inter, denom = (a * b).sum(1), a.sum(1) + b.sum(1)
    return torch.where(denom > 0, 2 * inter / denom.clamp_min(1), torch.ones_like(denom))


def predicted_log_counts(pred: Tensor) -> tuple:
    """(log(1 + FP_hat), log(1 + FN_hat)) per image [B], FP_hat = sum q_FP, FN_hat = sum q_FN."""
    q = class_probs(pred)
    return q[:, FP].flatten(1).sum(1).log1p(), q[:, FN].flatten(1).sum(1).log1p()


def average_precision_from_hist(pos: Tensor, neg: Tensor) -> float:
    """AP from score histograms (bins ascending in score): sum over thresholds of
    (recall step) * precision, thresholds from high to low."""
    pos, neg = pos.double().flip(0), neg.double().flip(0)
    tp, fp = pos.cumsum(0), neg.cumsum(0)
    if tp[-1] <= 0:
        return float('nan')
    recall = tp / tp[-1]
    precision = tp / (tp + fp).clamp_min(1e-12)
    d_recall = torch.diff(recall, prepend=recall.new_zeros(1))
    return float((d_recall * precision).sum())


def _hist(score: Tensor, sel: Tensor) -> Tensor:
    idx = (score[sel].clamp(0, 1 - 1e-7) * N_BINS).long()
    return torch.bincount(idx, minlength=N_BINS).double()


# --------------------------------------------------------------------------------------
# Lightning module
# --------------------------------------------------------------------------------------

class ErrorMapLightningModule(GtFracSearchMixin, L.LightningModule):

    def __init__(
        self,
        wrapper: ScorePredictionWrapper,
        num_classes: int = 2,
        lr: float = 3.16e-5,
        patience: int = 20,
        ce_weight_fp: float = 3.5,
        ce_weight_fn: float = 23.0,
        dice_weight: float = 1.0,
        perturbations: str = 'predictor',
        adversarial_skip_epochs: int = 40,
        adversarial_warmup_epochs: int = 30,
        adv_frac_fp: float = 0.05,
        adv_frac_fn: float = 0.05,
        adv_min_pixels: float = 20.0,
        adv_search_step: float = 0.25,
        adv_search_growth: float = 1.25,
        adv_search_max_steps: int = 18,
        adv_overshoot_cap: float = 0.0,
        lr_monitor: str = 'val_loss',
        lr_schedule: str = 'plateau',
        lr_const_epochs: int = 90,
        lr_final: float = 3.16e-7,
        thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
        metadata: Optional[Dict] = None,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=['wrapper'])
        if int(num_classes) != 2:
            raise ValueError('the error-map head is implemented for binary segmentation (num_classes=2)')
        if perturbations not in ('none', 'predictor'):
            raise ValueError(f"perturbations must be 'none' or 'predictor', got {perturbations!r}")
        if lr_monitor not in LR_MONITORS:
            raise ValueError(f"lr_monitor must be one of {LR_MONITORS}, got {lr_monitor!r}")
        if adv_search_step <= 0 or adv_search_max_steps < 1 or adv_search_growth < 1:
            raise ValueError('need adv_search_step > 0, adv_search_growth >= 1, adv_search_max_steps >= 1')
        self.wrapper = wrapper
        self.num_classes = int(num_classes)
        self.lr = lr
        self.patience = patience
        self.dice_weight = float(dice_weight)
        self.register_buffer('ce_weights', torch.tensor([1.0, float(ce_weight_fp), float(ce_weight_fn)]),
                             persistent=False)
        self.perturbations = perturbations
        self.adversarial_skip_epochs = int(adversarial_skip_epochs)
        self.adversarial_warmup_epochs = int(adversarial_warmup_epochs)
        self.adv_frac_fp = float(adv_frac_fp)
        self.adv_frac_fn = float(adv_frac_fn)
        self.adv_min_pixels = float(adv_min_pixels)
        self.adv_search_step = float(adv_search_step)
        self.adv_search_growth = float(adv_search_growth)
        self.adv_search_max_steps = int(adv_search_max_steps)
        self.adv_overshoot_cap = float(adv_overshoot_cap)
        self.lr_monitor = lr_monitor
        if lr_schedule not in ('plateau', 'const_cosine'):
            raise ValueError(f"lr_schedule must be 'plateau' or 'const_cosine', got {lr_schedule!r}")
        if not 0 < lr_final <= lr:
            raise ValueError('need 0 < lr_final <= lr')
        self.lr_schedule = lr_schedule
        self.lr_const_epochs = int(lr_const_epochs)
        self.lr_final = float(lr_final)
        self.thresholds = tuple(float(t) for t in thresholds)
        self.metadata = metadata
        self._last_search: Dict[str, Tensor] = {}
        self._last_fp_grad_norm = float('nan')
        self._last_fn_grad_norm = float('nan')
        self.adversarial_batch: Optional[Dict[str, Tensor]] = None
        self.training_step_outputs: List[Dict] = []
        self.val_step_outputs: List[Dict] = []

    # -- helpers ------------------------------------------------------------------------

    def forward(self, x: Tensor) -> Tensor:
        return self.wrapper(x)

    def loss_terms(self, pred: Tensor, logits: Tensor, target: Tensor):
        """Per-image (total, weighted CE, Dice loss) [B]."""
        cls = error_classes(logits, target)
        m, g = _mask_and_label(logits, target)
        logp = F.log_softmax(pred.float(), dim=1)
        nll = -logp.gather(1, cls.unsqueeze(1)).squeeze(1)                  # [B, H, W]
        w = self.ce_weights[cls]
        ce = (w * nll).flatten(1).sum(1) / w.flatten(1).sum(1)
        ghat = soft_corrected(logp.exp(), m).flatten(1)
        gf = g.flatten(1).float()
        dice_loss = 1 - (2 * (ghat * gf).sum(1) + 1) / (ghat.sum(1) + gf.sum(1) + 1)
        return ce + self.dice_weight * dice_loss, ce, dice_loss

    def adversarial_inputs(self, x: Tensor, pred: Tensor, x_leaf: Tensor, target: Tensor, logits: Tensor):
        """gt_frac adversary with the head's directions (see module docstring); rows [:n]."""
        n = x.size(0)
        rows = slice(0, n)
        log_fp, log_fn = predicted_log_counts(pred[rows])
        d_fp, self._last_fp_grad_norm = self._direction(log_fp.sum(), x_leaf, rows)
        d_fn, self._last_fn_grad_norm = self._direction(log_fn.sum(), x_leaf, rows)
        a, b = self._gt_frac_search(x.detach(), d_fp, d_fn, target[:n], logits[:n])
        return (x.detach().float() + a * d_fp + b * d_fn).to(x.dtype).detach()

    # -- training -----------------------------------------------------------------------

    def training_step(self, batch, batch_idx):
        x = batch['input']
        t = batch['target'].long()
        t[t == -1] = 0
        n = x.size(0)
        use_adv = self.adversarial_active()
        adv = self.adversarial_batch if use_adv else None
        inputs, targets = [x], [t]
        if adv is not None:
            inputs.append(adv['input'])
            targets.append(adv['target'])
        x_all = torch.cat(inputs).detach().requires_grad_(use_adv)
        t_all = torch.cat(targets)

        logits = self(x_all)
        pred = self.wrapper.prediction                                   # [B, 3, H, W]
        total, ce, dice_loss = self.loss_terms(pred, logits, t_all)
        loss = total.mean()

        metrics = {
            'loss': loss.detach().view(1).cpu(),
            'loss_clean': total[:n].detach().mean().view(1).cpu(),
            'ce_clean': ce[:n].detach().mean().view(1).cpu(),
            'dice_loss_clean': dice_loss[:n].detach().mean().view(1).cpu(),
        }
        if adv is not None:
            up = slice(n, None)
            metrics['loss_adv'] = total[up].detach().mean().view(1).cpu()
            dice_a = hard_dice(logits[up], t_all[up], self.num_classes)
            metrics['adv_observed_delta'] = (adv['dice'] - dice_a).mean().view(1).cpu()
            fp_a, fn_a, _, _ = fp_fn_counts(hard_mask(logits[up].detach()), t_all[up], self.num_classes)
            g_a = adv['gt_size'].clamp_min(1)
            metrics['adv_rel_dfp_realized'] = ((fp_a - adv['hard_fp']) / g_a).mean().view(1).cpu()
            metrics['adv_rel_dfn_realized'] = ((fn_a - adv['hard_fn']) / g_a).mean().view(1).cpu()

        if use_adv:
            adv_x = self.adversarial_inputs(x, pred, x_all, t, logits)
            fp0, fn0, _, g0 = fp_fn_counts(hard_mask(logits[:n].detach()), t, self.num_classes)
            self.adversarial_batch = {
                'input': adv_x, 'target': t.detach(),
                'dice': hard_dice(logits[:n], t, self.num_classes),
                'hard_fp': fp0, 'hard_fn': fn0, 'gt_size': g0,
            }
            for k, v in self._last_search.items():
                metrics[f'adv_{k}'] = v
            metrics['adv_fp_grad_norm'] = torch.tensor([self._last_fp_grad_norm])
            metrics['adv_fn_grad_norm'] = torch.tensor([self._last_fn_grad_norm])

        self.training_step_outputs.append(metrics)
        return loss

    def on_train_epoch_end(self):
        outs = self.training_step_outputs
        keys = set().union(*[o.keys() for o in outs]) if outs else set()
        for key in sorted(keys):
            vals = torch.cat([o[key] for o in outs if key in o])
            self.log('train_loss' if key == 'loss' else f'train_{key}', vals.float().mean(),
                     on_epoch=True, prog_bar=key == 'loss', logger=True)
        self.log('effective_step_factor', self.effective_step_factor(), on_epoch=True, logger=True)
        self.log('lr', float(self.trainer.optimizers[0].param_groups[0]['lr']), on_epoch=True, logger=True)
        mean = lambda k: torch.cat([o[k] for o in outs if k in o]).float().nanmean().item() if k in keys else float('nan')
        line = (f"[epoch {self.current_epoch}] loss clean {mean('loss_clean'):.4f}"
                f" (ce {mean('ce_clean'):.4f} dice {mean('dice_loss_clean'):.4f}) adv {mean('loss_adv'):.4f}")
        if 'adv_reach_fp' in keys:
            line += (f" | target dFP/|G| {mean('adv_rel_target_fp'):.3f} dFN/|G| {mean('adv_rel_target_fn'):.3f}"
                     f" | search: dFP {mean('adv_rel_dfp'):+.3f} dFN {mean('adv_rel_dfn'):+.3f}"
                     f" reached FP {mean('adv_reach_fp'):.2f} FN {mean('adv_reach_fn'):.2f}"
                     f" capped {mean('adv_capped'):.2f}"
                     f" a {mean('adv_step_fp'):.2f} b {mean('adv_step_fn'):.2f}"
                     f" | realized dFP {mean('adv_rel_dfp_realized'):+.3f} dFN {mean('adv_rel_dfn_realized'):+.3f}"
                     f" true Dice drop {mean('adv_observed_delta'):+.3f}")
        print(line)
        self.training_step_outputs.clear()

    # -- evaluation ---------------------------------------------------------------------

    def _map_stats(self, pred: Tensor, logits: Tensor, t: Tensor, prefix: str = '') -> Dict[str, Tensor]:
        """Per-image Dice of the U-Net and of g_hat (threshold grid), counts, and score
        histograms for the error detection (head q vs. baseline min(p, 1-p))."""
        q = class_probs(pred)
        m, g = _mask_and_label(logits, t)
        cls = error_classes(logits, t)
        gs, gf = soft_corrected(q, m).flatten(1), g.flatten(1).float()
        out = {
            'dice_unet': binary_dice(m, g).cpu(),
            'dice_ghat': torch.stack([binary_dice(corrected_mask(q, m, tau), g) for tau in self.thresholds], 1).cpu(),
            'soft_dice_ghat': ((2 * (gs * gf).sum(1) + 1) / (gs.sum(1) + gf.sum(1) + 1)).cpu(),
            'pred_log_counts': torch.stack(predicted_log_counts(pred), 1).cpu(),             # [B, 2]
            'true_log_counts': torch.stack([(cls == FP).flatten(1).sum(1), (cls == FN).flatten(1).sum(1)],
                                           1).float().log1p().cpu(),
            'gt_size': g.flatten(1).sum(1).float().cpu(),
        }
        qflip = q[:, FP] + q[:, FN]
        p = torch.sigmoid(logits.detach().float()).reshape_as(qflip)
        base = 2 * torch.minimum(p, 1 - p)                    # min(p, 1-p) scaled to [0, 1]
        err = cls != RIGHT
        hists = []
        for region in (m, ~m):                                # inside M: FP detection, outside: FN
            for score in (qflip, base):
                hists.append(torch.stack([_hist(score, region & err), _hist(score, region & ~err)]))
        out['hist'] = torch.stack(hists).view(1, 2, 2, 2, N_BINS).cpu()   # [1, region, score, pos/neg, bins]
        return {prefix + k: v for k, v in out.items()}

    @torch.enable_grad()
    def eval_step(self, batch, adversarial: bool) -> Dict[str, Tensor]:
        x = batch['input']
        t = batch['target'].long()
        t[t == -1] = 0
        x_leaf = x.detach().requires_grad_(adversarial)
        logits = self(x_leaf)
        pred = self.wrapper.prediction
        total, ce, dice_loss = self.loss_terms(pred, logits, t)
        out = {'loss': total.detach().cpu(), 'ce': ce.detach().cpu(), 'dice_loss': dice_loss.detach().cpu()}
        out.update(self._map_stats(pred.detach(), logits.detach(), t))
        if adversarial:
            adv_x = self.adversarial_inputs(x, pred, x_leaf, t, logits)
            with torch.no_grad():
                logits_a = self(adv_x)
                pred_a = self.wrapper.prediction
                total_a, _, _ = self.loss_terms(pred_a, logits_a, t)
            fp0, fn0, _, g = fp_fn_counts(hard_mask(logits.detach()), t, self.num_classes)
            fp_a, fn_a, _, _ = fp_fn_counts(hard_mask(logits_a), t, self.num_classes)
            gs = g.clamp_min(1)
            b_fp, b_fn = self.gt_frac_budget(g)
            out.update({
                'adv_loss': total_a.cpu(),
                'adv_dice_drop': (hard_dice(logits, t, self.num_classes) - hard_dice(logits_a, t, self.num_classes)).cpu(),
                'adv_rel_dfp': ((fp_a - fp0) / gs).mean(1).cpu(),
                'adv_rel_dfn': ((fn_a - fn0) / gs).mean(1).cpu(),
                'adv_reach_fp': ((fp_a - fp0) >= b_fp).all(1).float().cpu(),
                'adv_reach_fn': ((fn_a - fn0) >= b_fn).all(1).float().cpu(),
            })
            out.update(self._map_stats(pred_a.detach(), logits_a, t, prefix='adv_'))
        return out

    def validation_step(self, batch, batch_idx):
        self.val_step_outputs.append(self.eval_step(batch, adversarial=self.adversarial_active()))

    def on_validation_epoch_end(self):
        outs = merge_outputs(self.val_step_outputs)
        val_loss = outs['loss'].mean()
        if 'adv_loss' in outs and self.current_epoch >= self.adversarial_skip_epochs + 1:
            val_loss = val_loss + outs['adv_loss'].mean()     # same structure as the score predictor
        self.log('val_loss', val_loss, on_epoch=True, prog_bar=True, logger=True)
        self.log('val_loss_clean', outs['loss'].mean(), on_epoch=True, logger=True)
        for k in ('ce', 'dice_loss', 'adv_loss', 'adv_dice_drop', 'adv_rel_dfp', 'adv_rel_dfn',
                  'adv_reach_fp', 'adv_reach_fn'):
            if k in outs:
                self.log(f'val_{k}', outs[k].float().mean(), on_epoch=True, logger=True)
        for name, val in summary_metrics(outs, self.thresholds).items():
            self.log(f'val_{name}', val, on_epoch=True, logger=True)
        self.val_step_outputs.clear()

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        return self.eval_step(batch, adversarial=False)

    def lr_factor(self, epoch: int, max_epochs: int) -> float:
        """'const_cosine' (as the score predictor, audit 2026-12-09): constant until lr_const_epochs,
        then cosine from lr to lr_final, reached in the last epoch."""
        if epoch < self.lr_const_epochs:
            return 1.0
        ratio = self.lr_final / self.lr
        span = max(1, max_epochs - 1 - self.lr_const_epochs)
        t = min(1.0, (epoch - self.lr_const_epochs) / span)
        return ratio + (1.0 - ratio) * 0.5 * (1.0 + math.cos(math.pi * t))

    def configure_optimizers(self):
        optimizer = Adam(self.wrapper.prediction_head.parameters(), lr=self.lr)
        if self.lr_schedule == 'const_cosine':
            max_epochs = int(self.trainer.max_epochs)
            return {
                'optimizer': optimizer,
                'lr_scheduler': {
                    'scheduler': LambdaLR(optimizer, lambda e: self.lr_factor(e, max_epochs)),
                    'interval': 'epoch',
                    'frequency': 1,
                },
            }
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': ReduceLROnPlateau(optimizer, mode='min', patience=self.patience),
                'monitor': self.lr_monitor,
                'frequency': 1,
            },
        }


# --------------------------------------------------------------------------------------
# summaries
# --------------------------------------------------------------------------------------

def merge_outputs(batches: List[Dict[str, Tensor]]) -> Dict[str, Tensor]:
    """Concatenate per-image outputs; sum the histograms (keys ending in 'hist')."""
    keys = batches[0].keys()
    return {k: (torch.cat([b[k] for b in batches]).sum(0, keepdim=True) if k.endswith('hist')
                else torch.cat([b[k] for b in batches])) for k in keys}


def _corr(a: Tensor, b: Tensor) -> float:
    a, b = a.flatten().double(), b.flatten().double()
    if a.numel() < 2 or a.std() == 0 or b.std() == 0:
        return float('nan')
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def summary_metrics(outs: Dict[str, Tensor], thresholds: Sequence[float], tau: float = 0.5,
                    prefix: str = '') -> Dict[str, float]:
    """Dice of U-Net and g_hat (at `tau`), share of improved / worsened images, AP of the error
    detection inside / outside the mask (head vs. min(p, 1-p)), count correlations."""
    thresholds = list(thresholds)
    j = min(range(len(thresholds)), key=lambda i: abs(thresholds[i] - tau))
    du, dg = outs[prefix + 'dice_unet'], outs[prefix + 'dice_ghat'][:, j]
    diff = dg - du
    found = du >= 0.1                                         # not a missed prostate
    m = {
        'dice_unet': float(du.mean()),
        'dice_ghat': float(dg.mean()),
        'dice_gain': float(diff.mean()),
        'soft_dice_ghat': float(outs[prefix + 'soft_dice_ghat'].mean()),
        'frac_improved': float((diff > 1e-3).float().mean()),
        'frac_worsened': float((diff < -1e-3).float().mean()),
        'dice_gain_found': float(diff[found].mean()) if found.any() else float('nan'),
        'dice_gain_missed': float(diff[~found].mean()) if (~found).any() else float('nan'),
    }
    h = outs[prefix + 'hist'][0].double()                     # [region, score, pos/neg, bins]
    for r, region in enumerate(('fp', 'fn')):
        m[f'ap_{region}'] = average_precision_from_hist(h[r, 0, 0], h[r, 0, 1])
        m[f'ap_{region}_baseline'] = average_precision_from_hist(h[r, 1, 0], h[r, 1, 1])
    pl, tl = outs[prefix + 'pred_log_counts'], outs[prefix + 'true_log_counts']
    for c, name in enumerate(('fp', 'fn')):
        m[f'corr_log_{name}'] = _corr(pl[:, c], tl[:, c])
        m[f'ratio_{name}'] = float(torch.expm1(pl[:, c]).sum() / torch.expm1(tl[:, c]).sum().clamp_min(1))
    return m


def best_threshold(outs: Dict[str, Tensor], thresholds: Sequence[float]) -> float:
    """Threshold with the highest mean Dice of g_hat (choose on the validation set)."""
    return float(list(thresholds)[int(outs['dice_ghat'].mean(0).argmax())])


# --------------------------------------------------------------------------------------
# construction / loading
# --------------------------------------------------------------------------------------

def get_error_map_module(data_cfg, model_cfg, unet: nn.Module, metadata: Optional[Dict] = None,
                         ckpt: Optional[str] = None) -> ErrorMapLightningModule:
    """Build (ckpt=None) or load the error-map head on top of a frozen copy of `unet`."""
    swivels = resolve_score_swivels(unet, model_cfg.swivels)
    output_shapes = find_shapes_for_swivels(
        model=unet, swivels=swivels, input_shape=OmegaConf.to_object(data_cfg.input_shape)
    )
    head = ErrorMapHead(
        output_shapes=output_shapes,
        coarse_blocks=int(getattr(model_cfg, 'coarse_blocks', 4)),
        fine_blocks=int(getattr(model_cfg, 'fine_blocks', 2)),
        min_channels=int(getattr(model_cfg, 'min_channels', 16)),
    )
    wrapper = ScorePredictionWrapper(
        model=unet,
        prediction_head=head,
        adapters=nn.ModuleList([ScorePredictionAdapter(swivel=s) for s in swivels]),
        placement=getattr(model_cfg, 'hook_placement', 'pre'),
    )
    wrapper.freeze_normalization_layers()
    wrapper.freeze_model()
    kwargs = dict(
        num_classes=int(model_cfg.num_classes),
        lr=float(model_cfg.lr),
        patience=int(model_cfg.patience),
        ce_weight_fp=float(model_cfg.ce_weight_fp),
        ce_weight_fn=float(model_cfg.ce_weight_fn),
        dice_weight=float(model_cfg.dice_weight),
        perturbations=str(model_cfg.perturbations),
        adversarial_skip_epochs=int(model_cfg.adversarial_skip_epochs),
        adversarial_warmup_epochs=int(model_cfg.adversarial_warmup_epochs),
        adv_frac_fp=float(model_cfg.adv_frac_fp),
        adv_frac_fn=float(model_cfg.adv_frac_fn),
        adv_min_pixels=float(model_cfg.adv_min_pixels),
        adv_search_step=float(model_cfg.adv_search_step),
        adv_search_growth=float(model_cfg.adv_search_growth),
        adv_search_max_steps=int(model_cfg.adv_search_max_steps),
        adv_overshoot_cap=float(getattr(model_cfg, 'adv_overshoot_cap', 0.0)),
        lr_monitor=str(getattr(model_cfg, 'lr_monitor', 'val_loss')),
        lr_schedule=str(getattr(model_cfg, 'lr_schedule', 'plateau')),
        lr_const_epochs=int(getattr(model_cfg, 'lr_const_epochs', 90)),
        lr_final=float(getattr(model_cfg, 'lr_final', 3.16e-7)),
        metadata=metadata,
    )
    if ckpt is None:
        return ErrorMapLightningModule(wrapper=wrapper, **kwargs)
    return ErrorMapLightningModule.load_from_checkpoint(checkpoint_path=ckpt, wrapper=wrapper, **kwargs)
