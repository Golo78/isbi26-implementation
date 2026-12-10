"""Refinement-space augmentation for the mu-hat predictor (trajectory augmentation).

Problem
-------
At test time the latent TTA (`model/latent_adapter.py`, `run_latent_tta`) ascends mu-hat
through a per-sample, per-channel affine (gamma, beta) on the OUTPUT of the InstanceNorms at
the adaptation sites [0, 17].  The states it visits are activations that may have no
pre-image in image space, and mu-hat was never trained on them.  Along the trajectory mu-hat
decouples from the true Dice (Goodhart drift): on 3T->1.5T cos(grad mu, grad Dice) w.r.t.
gamma/beta falls from +0.35..+0.40 at step 0 to ~0 by step 50-100 (audit 2026-12-03/07).

Idea (on-policy trajectory augmentation, cf. Deep Value Networks, Gygli et al. 2017)
------------------------------------------------------------------------------------
During training, additionally show the predictor the states its own ascent produces,
labelled with the TRUE Dice of the hard U-Net mask in that state:

  1. start state: a training image, degraded in IMAGE space along -grad_x mu-hat (the
     existing adversary direction) with a per-image step length found by line search, so
     that the true Dice drops by d ~ U[drop_min, drop_max] (default 0.1-0.6).  Test images
     are real images, so their start activations do have a pre-image; the degradation gives
     start states with room to improve (training Dice ~0.93-0.96, test gain is concentrated
     at start Dice 0.1-0.7).  `degrade='none'` starts from the clean image (July variant).
  2. trajectory: the same ascent as the TTA -- Adam (lr 0.01) on +mu-hat of the CURRENT
     predictor in (log_gamma, beta) at the same sites and placement ('post').
  3. label: every visited state is a training sample with the true Dice as target (same
     Beta NLL as the clean / adversarial chunks).  The direction comes from mu-hat, never
     from the label (no oracle path).

Mechanics
---------
A pool of `pool` trajectories lives across training steps.  Each training step advances
every trajectory by `steps_per_iter` ascent steps and trains on the current states; a
trajectory is restarted (new image, new degradation) after `horizon` steps, so the trained
states are spread uniformly over steps 0..horizon (default 100 = TTA horizon).  Restarts are
staggered (random first lifetime).  Adam moments are kept per row with a per-row step count,
so rows of different age share the tensors without breaking the bias correction.

The prediction head runs in EVAL mode (BatchNorm running statistics) for the ascent and for
the trajectory loss: that is exactly the function the TTA uses, and the BatchNorm running
statistics are not polluted by the trajectory chunk.

`refine_bn` (BatchNorm ablation, 2026-12-10; the default 'eval' is the behaviour above):
  'eval'   ascent and trajectory loss in eval mode, base loss in train mode (batch stats).
  'frozen' from refine_start_epoch on, the head's BatchNorm layers stay in eval mode for the base
           loss too (running stats frozen at their ep-40 values): both losses train the same function.
  'train'  ascent in eval mode (= the TTA function), trajectory loss in TRAIN mode on the pool
           concatenated with the clean batch (batch stats over both, running stats updated by both);
           loss only on the pool rows.  The U-Net is frozen as always.  All
trajectory forwards run in fp32 (the head divides its input by 1000, so d mu / d gamma
underflows in fp16, see `run_latent_tta`).

The adapters are NOT registered on the module (plain list, as in latent_adapter), so the
checkpoint is a normal score-predictor checkpoint, loadable with
`ScorePredictionWrapperLightningModule.load_from_checkpoint` (the extra hparams are ignored).
They are switched off outside the trajectory forwards.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import torch
from torch import Tensor

import sys
sys.path.append('../')
from losses import unified_score_loss
from model.latent_adapter import (
    LatentAffineAdapter,
    attach_latent_adapters,
    resolve_swivels,
)
from model.score_adapter import (
    ScorePredictionWrapperLightningModule,
    get_score_prediction_module,
)


AGE_BINS = (0, 10, 40)  # lower edges of the logged age bins (last bin open to horizon)


def hard_dice(mask: Tensor, target: Tensor) -> Tensor:
    """Binary Dice per sample; both [B,1,H,W] in {0,1}.  Empty/empty counts as 1."""
    m = mask.flatten(1).float()
    t = target.flatten(1).float()
    inter = (m * t).sum(1)
    denom = m.sum(1) + t.sum(1)
    return torch.where(denom > 0, 2 * inter / denom.clamp_min(1e-8), torch.ones_like(denom))


class RefinementAugmentedScoreModule(ScorePredictionWrapperLightningModule):
    """mu-hat predictor trained additionally on its own latent-TTA trajectories."""

    def __init__(
        self,
        *args,
        refine_sites: Sequence[int] = (0, 17),
        refine_pool: int = 15,
        refine_horizon: int = 100,
        refine_steps_per_iter: int = 2,
        refine_lr: float = 0.01,
        refine_weight: float = 0.5,
        refine_start_epoch: int = 40,
        refine_degrade: str = 'mu_descent',
        refine_drop_min: float = 0.1,
        refine_drop_max: float = 0.6,
        refine_seed: int = 0,
        refine_bn: str = 'eval',
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if self.num_classes != 2:
            raise NotImplementedError('refinement augmentation is implemented for binary U-Nets only')
        if refine_degrade not in ('mu_descent', 'none'):
            raise ValueError(f"refine_degrade must be 'mu_descent' or 'none', got {refine_degrade!r}")
        if not 0 <= refine_drop_min <= refine_drop_max <= 1:
            raise ValueError('need 0 <= refine_drop_min <= refine_drop_max <= 1')
        if refine_bn not in ('eval', 'frozen', 'train'):
            raise ValueError(f"refine_bn must be 'eval', 'frozen' or 'train', got {refine_bn!r}")
        self.refine_bn = refine_bn
        self.refine_sites = [int(s) for s in refine_sites]
        self.refine_pool = int(refine_pool)
        self.refine_horizon = int(refine_horizon)
        self.refine_steps_per_iter = int(refine_steps_per_iter)
        self.refine_lr = float(refine_lr)
        self.refine_weight = float(refine_weight)
        self.refine_start_epoch = int(refine_start_epoch)
        self.refine_degrade = refine_degrade
        self.refine_drop_min = float(refine_drop_min)
        self.refine_drop_max = float(refine_drop_max)
        self._gen = torch.Generator().manual_seed(int(refine_seed))
        # line-search grid for the degradation step length (normalized image gradient)
        self._deg_grid = [0.25 * 1.4 ** k for k in range(17)]  # 0.25 .. ~54
        self._adapters: List[LatentAffineAdapter] = []
        self._pool_ready = False
        self._refine_log: Dict[str, List[float]] = {}

    # ------------------------------------------------------------------------------
    # adapters and pool state
    # ------------------------------------------------------------------------------

    def _attach(self, device: torch.device, spatial: Sequence[int], extra_rows: int = 0) -> None:
        # extra_rows: identity rows (log_gamma = beta = 0, never updated) for the clean batch that
        # refine_bn='train' concatenates after the pool
        sites = resolve_swivels(self.wrapper.model, self.refine_sites)
        self._adapters, self._handles = attach_latent_adapters(
            self.wrapper, sites, max_batch=self.refine_pool + int(extra_rows),
            input_shape=(1, 1, *spatial), device=str(device), placement='post',
        )
        self._adapters_on(False)

    def _adapters_on(self, on: bool) -> None:
        for a in self._adapters:
            a.active = bool(on)

    def _params(self) -> List[Tensor]:
        return [p for a in self._adapters for p in a.parameters_list()]

    def _init_pool(self, x: Tensor, y: Tensor) -> None:
        P = self.refine_pool
        self._x = torch.zeros((P, *x.shape[1:]), device=x.device, dtype=torch.float32)
        self._y = torch.zeros((P, *y.shape[1:]), device=y.device, dtype=y.dtype)
        self._age = torch.zeros(P, dtype=torch.long)
        # staggered first lifetimes, so restarts (and ages) are spread from the start
        self._life = torch.randint(1, self.refine_horizon + 1, (P,), generator=self._gen)
        self._m = [torch.zeros_like(p) for p in self._params()]
        self._v = [torch.zeros_like(p) for p in self._params()]
        self._mu0 = torch.zeros(P)
        self._dice0 = torch.zeros(P)
        self._restart(torch.arange(P), x, y)
        self._pool_ready = True

    @torch.no_grad()
    def _plain_forward(self, x: Tensor):
        """U-Net + head with the latent adapters off (identity)."""
        self._adapters_on(False)
        logits = self.wrapper(x)
        return logits, self.wrapper.prediction

    def _degrade(self, x0: Tensor, y0: Tensor) -> Dict[str, Tensor]:
        """Step along -grad_x mu-hat, per-image length chosen so the Dice drops by d ~ U[min,max]."""
        self._adapters_on(False)
        with torch.enable_grad():
            xg = x0.detach().clone().requires_grad_(True)
            logits = self.wrapper(xg)
            mu = self.wrapper.prediction[:, 0, 0]
            (g,) = torch.autograd.grad(mu.sum(), xg)
        g = g / (g.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-8)
        d_clean = hard_dice((logits.detach() > 0).long(), y0)
        drop = self.refine_drop_min + (self.refine_drop_max - self.refine_drop_min) * torch.rand(
            x0.size(0), generator=self._gen).to(x0.device)
        target = (d_clean - drop).clamp_min(0.0)
        best_x = x0.clone()
        best_err = (d_clean - target).abs()  # error of f = 0
        best_d = d_clean.clone()
        with torch.no_grad():
            for f in self._deg_grid:
                xc = x0 - f * g
                dc = hard_dice((self.wrapper.model(xc) > 0).long(), y0)
                err = (dc - target).abs()
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_d = torch.where(better, dc, best_d)
                best_x[better] = xc[better]
        return {'x': best_x, 'd_clean': d_clean, 'd_start': best_d, 'target': target}

    def _restart(self, rows: Tensor, x: Tensor, y: Tensor) -> None:
        n = rows.numel()
        if n == 0:
            return
        src = torch.randint(0, x.size(0), (n,), generator=self._gen).to(x.device)
        x0 = x[src].detach().float()
        y0 = y[src].detach()
        if self.refine_degrade == 'mu_descent':
            deg = self._degrade(x0, y0)
            x0 = deg['x']
            self._log('refine_start_dice_clean', deg['d_clean'])
            self._log('refine_start_drop', deg['d_clean'] - deg['d_start'])
            self._log('refine_start_target_err', (deg['d_start'] - deg['target']).abs())
        rd = rows.to(x.device)
        self._x[rd] = x0
        self._y[rd] = y0
        with torch.no_grad():
            for p in self._params():
                p[rd] = 0.0
            for m, v in zip(self._m, self._v):
                m[rd] = 0.0
                v[rd] = 0.0
        self._age[rows] = 0
        if self._pool_ready:
            self._life[rows] = self.refine_horizon
        logits, pred = self._plain_forward(x0)
        mask = (logits > 0).long()
        self._mu0[rows] = pred[:, 0, 0].float().cpu()
        self._dice0[rows] = hard_dice(mask, y0).float().cpu()
        self._log('refine_start_dice', self._dice0[rows])
        size_ratio = mask.flatten(1).sum(1).float() / y0.flatten(1).sum(1).float().clamp_min(1)
        self._log('refine_start_size_ratio', size_ratio)
        self._log('refine_start_undersegmented', (size_ratio < 1).float())

    # ------------------------------------------------------------------------------
    # ascent (as in run_latent_tta: Adam on +mu-hat, per-row moments)
    # ------------------------------------------------------------------------------

    def _ascent_step(self) -> None:
        params = self._params()
        for p in params:
            p.requires_grad_(True)
        self._adapters_on(True)
        try:
            with torch.enable_grad():
                self.wrapper(self._x)
                mu = self.wrapper.prediction[:, 0, 0].clamp(1e-6, 1 - 1e-6)
                grads = torch.autograd.grad(mu.sum(), params)
        finally:
            self._adapters_on(False)
        b1, b2, eps = 0.9, 0.999, 1e-8
        t = (self._age + 1).to(self._x.device).float().view(-1, 1, 1, 1)
        with torch.no_grad():
            P = self.refine_pool  # rows >= P (refine_bn='train' only) are identity rows, never updated
            for p, g, m, v in zip(params, grads, self._m, self._v):
                g = torch.nan_to_num(g[:P].float(), nan=0.0, posinf=0.0, neginf=0.0)
                m, v = m[:P], v[:P]
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                m_hat = m / (1 - b1 ** t)
                v_hat = v / (1 - b2 ** t)
                p[:P].add_(self.refine_lr * m_hat / (v_hat.sqrt() + eps))  # ascent
                p.requires_grad_(False)
        self._age += 1

    # ------------------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------------------

    def refine_active(self) -> bool:
        return self.refine_weight > 0 and self.current_epoch >= self.refine_start_epoch

    def _refine_iteration(self, batch) -> Tensor:
        x = batch['input']
        y = batch['target'].long().clone()
        y[y == -1] = 0
        if not self._adapters:
            self._attach(x.device, x.shape[-2:], extra_rows=x.size(0) if self.refine_bn == 'train' else 0)
        head = self.wrapper.prediction_head
        head_mode = head.training
        head.eval()  # BatchNorm running statistics, as in the TTA
        try:
            with torch.autocast(device_type=x.device.type, enabled=False):
                if not self._pool_ready:
                    self._init_pool(x.float(), y)
                else:
                    self._restart(torch.nonzero(self._age >= self._life).flatten(), x.float(), y)
                for _ in range(self.refine_steps_per_iter):
                    self._ascent_step()
                P = self.refine_pool
                if self.refine_bn == 'train':
                    head.train()
                    n_extra = min(x.size(0), self._adapters[0].max_batch - P)
                    x_in = torch.cat([self._x, x[:n_extra].detach().float()], 0)
                else:
                    x_in = self._x
                self._adapters_on(True)
                try:
                    logits = self.wrapper(x_in)[:P]
                    prediction = self.wrapper.prediction[:P]
                finally:
                    self._adapters_on(False)
                mask = (logits > 0).long().detach()
                loss, pred_score, true_score = unified_score_loss(
                    predicted_segmentation=mask,
                    target_segmentation=self._y,
                    prediction=prediction,
                    metric_type=self.loss_fn,
                    num_classes=self.num_classes,
                    return_scores=True,
                    use_heads='all',
                    kappa_reg_weight=0.001,
                    beta=self.current_beta(),
                    likelihood=self.likelihood,
                )
        finally:
            head.train(head_mode)
        self._log_states(pred_score[:, 0].detach().float().cpu(), true_score[:, 0].detach().float().cpu())
        self._log('refine_loss', loss.detach().float().mean().view(1).cpu())
        return loss.mean()

    def _freeze_head_bn(self) -> None:
        for m in self.wrapper.prediction_head.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()

    def training_step(self, batch, batch_idx):
        if self.refine_bn == 'frozen' and self.refine_active():
            self._freeze_head_bn()  # every step: Lightning switches back to train() after validation
        base = super().training_step(batch, batch_idx)
        if not self.refine_active():
            return base
        return base + self.refine_weight * self._refine_iteration(batch)

    # ------------------------------------------------------------------------------
    # logging
    # ------------------------------------------------------------------------------

    def _log(self, key: str, values: Tensor) -> None:
        self._refine_log.setdefault(key, []).extend(values.detach().float().flatten().cpu().tolist())

    def _log_states(self, mu: Tensor, dice: Tensor) -> None:
        age = self._age.clone()
        edges = list(AGE_BINS) + [self.refine_horizon + 1]
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (age >= lo) & (age < hi)
            if not sel.any():
                continue
            tag = f'{lo}-{hi - 1}'
            self._log(f'refine_gap_age{tag}', mu[sel] - dice[sel])          # Goodhart gap
            self._log(f'refine_dmu_age{tag}', mu[sel] - self._mu0[sel])     # flatness monitor
            self._log(f'refine_ddice_age{tag}', dice[sel] - self._dice0[sel])
        self._log('refine_state_dice', dice)
        self._log('refine_state_mu', mu)

    def on_train_epoch_end(self):
        super().on_train_epoch_end()
        for key, vals in self._refine_log.items():
            if vals:
                self.log(key, float(sum(vals) / len(vals)), on_epoch=True, logger=True)
        self._refine_log = {}


REFINE_KEYS = (
    'refine_sites', 'refine_pool', 'refine_horizon', 'refine_steps_per_iter', 'refine_lr',
    'refine_weight', 'refine_start_epoch', 'refine_degrade', 'refine_drop_min',
    'refine_drop_max', 'refine_seed', 'refine_bn',
)


def get_refine_score_prediction_module(data_cfg, model_cfg, unet, metadata, ckpt=None):
    """Same predictor as `get_score_prediction_module`, trained with refinement augmentation.

    The refine_* options are read from model_cfg (missing ones keep their defaults).
    """
    if ckpt is not None:
        raise ValueError('refinement module: load trained checkpoints with '
                         'ScorePredictionWrapperLightningModule.load_from_checkpoint')
    base = get_score_prediction_module(
        data_cfg=data_cfg, model_cfg=model_cfg, unet=unet, metadata=metadata, ckpt=None)
    hp = dict(base.hparams)
    extra = {k: getattr(model_cfg, k) for k in REFINE_KEYS if getattr(model_cfg, k, None) is not None}
    if 'refine_sites' in extra:
        extra['refine_sites'] = [int(s) for s in extra['refine_sites']]
    print(f'[refine] trajectory augmentation: {extra}')
    return RefinementAugmentedScoreModule(wrapper=base.wrapper, loss_fn=base.loss_fn, **hp, **extra)
