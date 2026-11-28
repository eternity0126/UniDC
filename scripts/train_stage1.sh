#!/usr/bin/env bash

python run.py \
  --config-name stage1 \
  exp_name=unidc_stage1 \
  trainer.mode=train \
  trainer.devices=[0,1,2,3] \
  data.batch_size=4 \
  trainer.lr_g=1e-4
