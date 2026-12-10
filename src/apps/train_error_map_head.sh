#!/usr/bin/env bash
set -euo pipefail
# Train + evaluate the error-map head (model/error_map_head.py).
# Same data, U-Net checkpoints, batch size, epochs, adversary schedule and checkpointing as the
# FP/FN heads (train_fpfn_head.sh) with the gt_frac adversary.
# Checkpoints: pre-trained/v2/error-map-heads/pmri_<split>_errmap_predictor-adversarial-location_ce-<NAME>_<k>_<date>_val-*.ckpt
# Evaluation:  results/error_map_head/<ckpt name>/eval_data.pkl
#
# Environment overrides
#   CUDA_DEVICE, SPLITS (default threet-to-onepointfivet), ITERATIONS ("0 1 2 3 4"), N_EPOCHS (400),
#   N_BATCHES (100), CKPT_START_EPOCH (150), PERTURBATION (predictor | none)
#   DICE_WEIGHT       1.0 = variant A (CE + Dice of g_hat) | 0.0 = variant B (CE only, tau chosen on val)
#   CE_WEIGHT_FP / CE_WEIGHT_FN  class weights (3.5 / 23.0)
#   ADV_FRAC_FP / ADV_FRAC_FN (0.05 / 0.05), ADV_MIN_PIXELS (20), ADV_SEARCH_STEP (0.25),
#   ADV_SEARCH_GROWTH (1.25), ADV_SEARCH_MAX_STEPS (18), ADV_OVERSHOOT_CAP (0 = off), LR_MONITOR (val_loss), LOGGING (True)
#   LR_SCHEDULE (plateau | const_cosine), LR_CONST_EPOCHS (90), LR_FINAL (3.16e-7), SAVE_LAST_CKPT (False)
#   NAME_OVERRIDE     checkpoint name prefix (default emapdice; e.g. emapce for DICE_WEIGHT=0)

CUDA_DEVICE=${CUDA_DEVICE:-0}
SPLITS=${SPLITS:-threet-to-onepointfivet}
ITERATIONS=${ITERATIONS:-"0 1 2 3 4"}
N_EPOCHS=${N_EPOCHS:-400}
N_BATCHES=${N_BATCHES:-100}
CKPT_START_EPOCH=${CKPT_START_EPOCH:-150}
PERTURBATION=${PERTURBATION:-predictor}
ADVERSARIAL_SKIP_EPOCHS=${ADVERSARIAL_SKIP_EPOCHS:-40}
ADVERSARIAL_WARMUP_EPOCHS=${ADVERSARIAL_WARMUP_EPOCHS:-30}
DICE_WEIGHT=${DICE_WEIGHT:-1.0}
CE_WEIGHT_FP=${CE_WEIGHT_FP:-3.5}
CE_WEIGHT_FN=${CE_WEIGHT_FN:-23.0}
ADV_FRAC_FP=${ADV_FRAC_FP:-0.05}
ADV_FRAC_FN=${ADV_FRAC_FN:-0.05}
ADV_MIN_PIXELS=${ADV_MIN_PIXELS:-20}
ADV_SEARCH_STEP=${ADV_SEARCH_STEP:-0.25}
ADV_SEARCH_GROWTH=${ADV_SEARCH_GROWTH:-1.25}
ADV_SEARCH_MAX_STEPS=${ADV_SEARCH_MAX_STEPS:-18}
ADV_OVERSHOOT_CAP=${ADV_OVERSHOOT_CAP:-0.0}
LR_MONITOR=${LR_MONITOR:-val_loss}
LR_SCHEDULE=${LR_SCHEDULE:-plateau}      # plateau | const_cosine
LR_CONST_EPOCHS=${LR_CONST_EPOCHS:-90}
LR_FINAL=${LR_FINAL:-3.16e-7}
SAVE_LAST_CKPT=${SAVE_LAST_CKPT:-False}  # True: also keep the last-epoch checkpoint (_last-)
LOGGING=${LOGGING:-True}
TRAIN=${TRAIN:-True}
TEST=${TEST:-True}
BATCH_SIZE=${BATCH_SIZE:-30}
CKPT_DIR=${CKPT_DIR:-pre-trained/v2/error-map-heads}  # v2 = fixed PMRI loader (old heads: pre-trained/error-map-heads)
RESULT_DIR=${RESULT_DIR:-error_map_head}

cd "$(dirname "$0")"
for ITER in $ITERATIONS; do
    NAME="${NAME_OVERRIDE:-emapdice}_$ITER"
    for SPLIT in $SPLITS; do
        echo "[$(date +%H:%M)] error-map head: pmri/$SPLIT name=$NAME dice_weight=$DICE_WEIGHT"
        CUDA_VISIBLE_DEVICES=$CUDA_DEVICE python train_error_map_head.py \
            +train="$TRAIN" \
            +test="$TEST" \
            +data=pmri \
            ++data.split="$SPLIT" \
            ++data.non_empty_target=True \
            ++data.train_transforms=global_transforms \
            ++data.batch_size="$BATCH_SIZE" \
            +unet=monai_unet \
            ++unet.out_channels=1 \
            +model=error_map_head \
            ++model.num_classes=2 \
            ++model.name="$NAME" \
            ++model.perturbations="$PERTURBATION" \
            ++model.adversarial_skip_epochs="$ADVERSARIAL_SKIP_EPOCHS" \
            ++model.adversarial_warmup_epochs="$ADVERSARIAL_WARMUP_EPOCHS" \
            ++model.dice_weight="$DICE_WEIGHT" \
            ++model.ce_weight_fp="$CE_WEIGHT_FP" \
            ++model.ce_weight_fn="$CE_WEIGHT_FN" \
            ++model.adv_frac_fp="$ADV_FRAC_FP" \
            ++model.adv_frac_fn="$ADV_FRAC_FN" \
            ++model.adv_min_pixels="$ADV_MIN_PIXELS" \
            ++model.adv_search_step="$ADV_SEARCH_STEP" \
            ++model.adv_search_growth="$ADV_SEARCH_GROWTH" \
            ++model.adv_search_max_steps="$ADV_SEARCH_MAX_STEPS" \
            ++model.adv_overshoot_cap="$ADV_OVERSHOOT_CAP" \
            ++model.lr_monitor="$LR_MONITOR" \
            ++model.lr_schedule="$LR_SCHEDULE" \
            ++model.lr_const_epochs="$LR_CONST_EPOCHS" \
            ++model.lr_final="$LR_FINAL" \
            +trainer=score_predictor_trainer \
            ++trainer.limit_train_batches="$N_BATCHES" \
            ++trainer.max_epochs="$N_EPOCHS" \
            ++trainer.ckpt_start_epoch="$CKPT_START_EPOCH" \
            ++trainer.logging="$LOGGING" \
            ++trainer.enable_train_loss_ckpt=False \
            ++trainer.save_last_ckpt="$SAVE_LAST_CKPT" \
            ++trainer.model_checkpoint.dirpath="$CKPT_DIR" \
            ++trainer.result_dir="$RESULT_DIR"
    done
done
echo "[$(date +%H:%M)] error-map head training done"
