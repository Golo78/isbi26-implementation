"""Train the error-map head (model/error_map_head.py) on a frozen U-Net and evaluate it.

Mirrors train_fpfn_head.py (same data module, U-Net lookup, trainer and checkpoint naming).
After training, the best-val checkpoint is evaluated on every test loader (train / val / test
of the split).  The flip threshold tau* with the best mean Dice of g_hat on the validation set
is chosen (relevant for variant B, dice_weight = 0) and summaries at tau = 0.5 and tau* are
written with the per-image outputs to results/<trainer.result_dir>/<ckpt name>/eval_data.pkl.

    python train_error_map_head.py +train=True +test=True +data=pmri ++data.split=threet-to-onepointfivet \
        +unet=monai_unet ++unet.out_channels=1 +model=error_map_head ++model.name=emapdice_0 \
        +trainer=score_predictor_trainer ++trainer.model_checkpoint.dirpath=pre-trained/v2/error-map-heads
"""
import sys, os
import pickle as pkl

import hydra
from omegaconf import OmegaConf

sys.path.append('../')
from data_utils import get_data_module
from model.unet import get_unet_module
from utils import find_unet_checkpoint, results_subdir
from model.score_adapter import get_score_prediction_module_trainer
from model.error_map_head import get_error_map_module, merge_outputs, summary_metrics, best_threshold


@hydra.main(config_path='../configs', version_base=None)
def main(cfg):
    datamodule = get_data_module(cfg=cfg.data)

    base_dir = os.path.join(cfg.trainer.root_dir, cfg.unet.checkpoint_dir)
    unet_ckpt = find_unet_checkpoint(
        base_dir, dataset=cfg.data.dataset, split=cfg.data.split,
        dropout=getattr(cfg.unet, 'dropout', None), newest=True, legacy_resampling=getattr(cfg.data, 'legacy_resampling', False), seed=getattr(cfg.unet, 'seed', None),
    )
    if unet_ckpt is None:
        raise FileNotFoundError(f"No UNet checkpoint in {base_dir} for {cfg.data.dataset}/{cfg.data.split}")
    cfg.unet.checkpoint_path = str(unet_ckpt)
    unet = get_unet_module(cfg=cfg.unet, metadata=OmegaConf.to_container(cfg.unet),
                           load_from_checkpoint=True).model

    print(OmegaConf.to_yaml(cfg))
    metadata = OmegaConf.to_container(cfg.model)
    metadata['unet_checkpoint'] = str(unet_ckpt)
    metadata['data_split'] = str(cfg.data.split)
    metadata['legacy_resampling'] = bool(getattr(cfg.data, 'legacy_resampling', False))  # which PMRI loader

    ckpt = None
    if not cfg.train:
        ckpt = os.path.join(cfg.trainer.root_dir, cfg.trainer.ckpt_dir, cfg.trainer.ckpt_name)
        assert os.path.exists(ckpt), f'Checkpoint not found at {ckpt}'
    model = get_error_map_module(cfg.data, cfg.model, unet, metadata=metadata, ckpt=ckpt)
    n_params = sum(p.numel() for p in model.wrapper.prediction_head.parameters())
    print(f'[info] error-map head: {n_params} parameters')
    trainer = get_score_prediction_module_trainer(data_cfg=cfg.data, model_cfg=cfg.model, trainer_cfg=cfg.trainer)

    if cfg.train:
        trainer.fit(model=model, datamodule=datamodule)
        ckpt = getattr(trainer.checkpoint_callback, 'best_model_path', None)
        if not ckpt:
            raise RuntimeError('training produced no checkpoint (trainer.ckpt_start_epoch > max_epochs?)')
        print(f'[info] best checkpoint: {ckpt}')

    if cfg.test:
        prediction = trainer.predict(model=model, datamodule=datamodule, ckpt_path=ckpt)
        loaders = datamodule.test_dataloader()
        if len(loaders) == 1:
            prediction = [prediction]
        evaluation = {}
        for key, batches in zip(loaders.keys(), prediction):
            outs = merge_outputs(batches)
            assert outs['dice_unet'].shape[0] == len(loaders[key].dataset), f'{key}: length mismatch'
            evaluation[key] = outs
        val_keys = [k for k in evaluation if k.endswith('_val')]
        tau_star = best_threshold(evaluation[val_keys[0]], model.thresholds) if val_keys else 0.5
        print(f'[info] flip threshold chosen on {val_keys[:1]}: tau* = {tau_star}')
        for key, outs in evaluation.items():
            outs['summary'] = summary_metrics(outs, model.thresholds, tau=0.5)
            outs['summary_tau_star'] = summary_metrics(outs, model.thresholds, tau=tau_star)
            for tag, s in (('tau=0.5', outs['summary']), (f'tau*={tau_star}', outs['summary_tau_star'])):
                print(f'[{key} {tag}] ' + '  '.join(f'{k} {v:.3f}' for k, v in s.items()))

        model_name = os.path.basename(ckpt).replace('0.', '0-').split('.ckpt')[0]
        save_dir = os.path.join(cfg.trainer.root_dir, results_subdir(cfg.data), cfg.trainer.result_dir, model_name)
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, 'eval_data.pkl'), 'wb') as f:
            pkl.dump({
                'metadata': {
                    'data': OmegaConf.to_container(cfg.data),
                    'unet': OmegaConf.to_container(cfg.unet),
                    'model': metadata,
                    'trainer': OmegaConf.to_container(cfg.trainer),
                    'checkpoint': ckpt,
                    'thresholds': list(model.thresholds),
                    'tau_star': tau_star,
                },
                'evaluation': evaluation,
            }, f)
        print(f'Saved to {save_dir}/eval_data.pkl')


if __name__ == '__main__':
    main()
