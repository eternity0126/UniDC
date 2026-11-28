#!/usr/bin/env bash

python run.py \
  --config-name test \
  exp_name=unidc_test \
  trainer.mode=test \
  model.ckpt_path=checkpoints/unidc.pth \
  trainer.devices=[0] \
  trainer.cpu=false \
  trainer.save_image=true
