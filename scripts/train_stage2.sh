#!/usr/bin/env bash

python run.py \
  --config-name stage2 \
  exp_name=unidc_stage2 \
  trainer.mode=train \
  model.ckpt_path=experiments/unidc_stage1/checkpoints/last.ckpt \
  model.loss.w_gan=0.1 \
  trainer.devices=[0,1,2,3] \
  data.batch_size=4 \
  trainer.lr_g=5e-5 \
  trainer.lr_d=2e-5
