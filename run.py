import math
import os
import warnings

os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="torchmetrics")
warnings.filterwarnings("ignore", module="torch.autograd.graph")

import hydra
import torch
from lightning import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint, RichModelSummary, RichProgressBar
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import DictConfig, OmegaConf

from src.data import DataModule
from src.nn import UniDC
from src.utils.config import parse_config
from src.utils.constant import LOGGING_EVERY_N_STEP, OUTPUT_DIR
from src.utils.logging import logging


def build_model(config):
    model_cfg = config.model
    kwargs = {
        "compressor_kwargs": model_cfg.compressor,
        "generator_kwargs": model_cfg.generator,
        "lmbda_range": model_cfg.rate.lmbda_range,
        "val_lmbda": model_cfg.rate.val_lmbda,
        "test_lmbda": model_cfg.rate.test_lmbda,
        "loss_kwargs": model_cfg.loss,
        "ckpt_path": model_cfg.ckpt_path,
        "trainer_cfg": config.trainer,
    }

    logging.info(f"Using model: UniDC (mode={config.trainer.mode})")
    return UniDC(**kwargs)


@hydra.main(version_base="1.3", config_path="config", config_name="stage1")
def main(cfg: DictConfig):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    config = parse_config(cfg)
    out_dir = os.path.join(OUTPUT_DIR, config.exp_name)
    os.makedirs(out_dir, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(out_dir, "config.yaml"))

    is_test = config.trainer.mode == "test"
    datamodule = DataModule(
        data_cfg=config.data,
        num_devices=len(config.trainer.devices),
        test_only=is_test,
    )
    is_test = datamodule.test_only or is_test

    modelmodule = build_model(config)

    if not is_test:
        num_epoch = math.ceil(
            config.trainer.steps / len(datamodule.train_dataloader()) * len(config.trainer.devices)
        )
        trainer = Trainer(
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=config.trainer.devices,
            strategy="ddp_find_unused_parameters_true",
            max_epochs=num_epoch,
            check_val_every_n_epoch=config.trainer.val_interval,
            default_root_dir=out_dir,
            log_every_n_steps=LOGGING_EVERY_N_STEP,
            precision=config.trainer.precision,
            num_sanity_val_steps=1,
            callbacks=[
                RichProgressBar(),
                ModelCheckpoint(
                    dirpath=os.path.join(out_dir, "checkpoints"),
                    every_n_epochs=config.trainer.val_interval,
                    save_last=True,
                ),
                RichModelSummary(max_depth=3),
            ],
            logger=TensorBoardLogger(save_dir=out_dir, version=0),
            deterministic="warn",
        )
        trainer.fit(modelmodule, datamodule, ckpt_path="last")

    if config.data.test:
        use_cpu = config.trainer.cpu or not torch.cuda.is_available()
        trainer = Trainer(
            accelerator="cpu" if use_cpu else "gpu",
            devices=1 if use_cpu else [config.trainer.devices[0]],
            default_root_dir=out_dir,
            callbacks=[
                RichProgressBar(),
                RichModelSummary(max_depth=3),
            ],
            logger=False,
            deterministic="warn",
            inference_mode=False,
        )
        test_ckpt_path = None if (is_test and config.model.ckpt_path is not None) else "last"
        trainer.test(modelmodule, datamodule, ckpt_path=test_ckpt_path)

    logging.info("Finish.")


if __name__ == "__main__":
    main()
