import lightning as L
import re
import logging
from rich.progress import Progress
from src.nn.base.utils import write_body, read_body, filesize
from src.core.models import update_registered_buffers
from src.core.entropy_models import EntropyBottleneck, GaussianConditional
from src.utils.logger import MetricsLogger
import torch, os
from torch import Tensor
from pathlib import Path
import torch.nn as nn
from typing import Dict, Any, Type
from typing import List, Tuple
from src.utils.config import TrainerConfig
from src.nn.base.metrics import MetricsCollector
from torchvision.utils import save_image

class BasicTrainer(L.LightningModule):
    """
    A trainer class inherits from PyTorch Lightning's LightningModule.
    """
    def __init__(self, trainer_cfg: TrainerConfig = None):
        super().__init__()

        # Set automatic optimization to False, as we will handle it manually
        self.automatic_optimization = False
        
        self.trainer_cfg = trainer_cfg if trainer_cfg is not None else TrainerConfig()
        
        # metrics collector
        self.metrics_collector = MetricsCollector()
        
        self.metrics_logger: MetricsLogger # will be initialized in `on_test_start`
        self.progress: Progress # will be initialized in `on_test_start`
        
    def __init_subclass__(cls):
        def on_validation_start_callback(func):
            def wrapper(self: BasicTrainer, *args, **kwargs):
                # attach the progress bar
                self.progress = self.trainer.progress_bar_callback.progress
                return func(self, *args, **kwargs)
            return wrapper
        
        if hasattr(cls, 'on_validation_start') and callable(cls.on_validation_start):
            cls.on_validation_start = on_validation_start_callback(cls.on_validation_start)
        
        def on_test_start_callback(func):
            def wrapper(self: BasicTrainer, *args, **kwargs):
                # initialize metrics logger
                self.metrics_logger = MetricsLogger(
                    save_dir=self.trainer.default_root_dir,
                )
                # attach the progress bar
                self.progress = self.trainer.progress_bar_callback.progress
    
                return func(self, *args, **kwargs)
            return wrapper
        
        if hasattr(cls, 'on_test_start') and callable(cls.on_test_start):
            cls.on_test_start = on_test_start_callback(cls.on_test_start)
            
        def on_test_end_callback(func):
            def wrapper(self: BasicTrainer, *args, **kwargs):
                result = func(self, *args, **kwargs)
                # save the metrics
                self.metrics_logger.save()
                return result
            return wrapper
        
        if hasattr(cls, 'on_test_end') and callable(cls.on_test_end):
            cls.on_test_end = on_test_end_callback(cls.on_test_end)
            
    @property
    def current_step(self):
        return self.global_step
        
    def bar_metrics(self, metrics: Dict[str, Any]):
        """
        Log metrics to the progress bar.
        """
        self.log_dict(
            {f"{k}": v for k, v in metrics.items()},
            prog_bar=True, on_step=True, on_epoch=False, 
            logger=False, sync_dist=False, rank_zero_only=True
        )
        
    def log_train_metrics(self, metrics: Dict[str, Any], model_name: str = None,): 
        if model_name is None:
            self.log_dict(
                {f"train/{k}": v for k, v in metrics.items()},
                on_step=True, on_epoch=False, logger=True, 
                sync_dist=False, rank_zero_only=True
            )
        else:
            self.log_dict(
                {f"train/{model_name}.{k}": v for k, v in metrics.items()},
                on_step=True, on_epoch=False, logger=True, 
                sync_dist=False, rank_zero_only=True
            )

    def log_val_metrics(self, metrics: Dict[str, Any], model_name: str = None):
        if model_name is None:
            self.log_dict(
                {f"val/{k}": v for k, v in metrics.items()},
                on_step=False, on_epoch=True, logger=True, sync_dist=True
            )
        else:
            self.log_dict(
                {f"val/{model_name}.{k}": v for k, v in metrics.items()},
                on_step=False, on_epoch=True, logger=True, sync_dist=True
            )

    def log_test_metrics(self, metrics: Dict[str, Any] = None, metrics_update: Dict[str, Any] = None, model_name: str = None): 
        if hasattr(self, "metrics_logger") is False:
            raise ValueError("The `metrics_logger` is not initialized. Please make sure the `on_test_start` method is called before logging test metrics.")
        if model_name is None:
            model_name = self.__class__.__name__
        if metrics is not None:
            self.metrics_logger.log(model_name, metrics)
        if metrics_update is not None:
            self.metrics_logger.log_without_avg(model_name, metrics_update)
                
    def log_train_monitor(self, monitor: Dict[str, Any]):
        """Log the training monitor metrics, such as learning rate.
        """
        self.log_dict(
            {f"train_monitor/{k}": v for k, v in monitor.items()},
            on_step=False, on_epoch=True, logger=True, 
            sync_dist=True, rank_zero_only=True
        )
        
    def log_images(self, tag: str, images: Tensor):
        """Log images to TensorBoard.
        Args:
            images (Tensor): The images to be logged. The shape is (N, C, H, W) and the value is in [0, 1].
        """
        self.logger.experiment.add_images(
            tag=tag,
            img_tensor=images,
            global_step=self.global_step,
            dataformats="NCHW"
        )
        
    def timer(self, metric_name: str, model_name: str = None, unit: str = "ms", cuda_sync=None):
        if model_name is None:
            model_name = self.__class__.__name__
        if cuda_sync is None:
            cuda_sync = (self.device != torch.device("cpu"))
        return self.metrics_logger.timer(model_name, metric_name, cuda_sync=cuda_sync, unit=unit)

    def on_train_batch_end(self, output, batch, batch_idx):
        """
        There are some operations can be implemented here:
        - Save the checkpoint of the model trained on mse-loss.
        - Switch to fine-tune the model on ms-ssim-loss after a certain number of steps.
        - Adjust the learning rate or other hyperparameters if needed.
        - Multi stage training (Loss function modification).
        """
        pass

    def training_step(self, batch, batch_idx):
        raise NotImplementedError("Please implement the `training_step` method in your trainer class.")

    def validation_step(self, batch, batch_idx):
        if self.trainer.local_rank == 0:
            logging.warning("The `validation_step` method is not implemented. Please implement it in your trainer class if you want to use validation.")
        
    def test_step(self, batch, batch_idx, dataloader_idx=0):
        raise NotImplementedError("Please implement the `test_step` method in your trainer class.")
    
    def configure_optimizers(self):
        raise NotImplementedError("Please implement the `configure_optimizers` method in your trainer class.")

    def write_bitstream(self, filename: str, strings: List[List[bytes]], shape: Tuple[int, int]) -> float:
        """Write the bitstream to a binary file and return the size in bits.

        Args:
            filename (str): The name of the file to save the bitstream.
            strings (List[List[bytes]]): The list of byte strings to be written. It's same with the format in `CompressAI`.
            shape (Tuple[int, int]): The shape of the latent representation. It's same with the format in `CompressAI`.

        Returns:
            float: The size of the bitstream in bits.
        """
        if not filename.endswith(".bin"):
            filename += ".bin"
        bin_path = os.path.join(
            self.trainer.default_root_dir,
            "bitstreams", filename
        )
        os.makedirs(os.path.dirname(bin_path), exist_ok=True)
        with Path(bin_path).open("wb") as f:
            write_body(f, shape, strings)
        size = filesize(bin_path)
        return float(size) * 8
                
    def read_bitstream(self, filename: str):
        """Read the bitstream from a binary file.
        Args:
            filename (str): The name of the file to read the bitstream.
        Returns:
            Tuple[List[List[bytes]], Tuple[int, int]]: The list of byte strings and the shape of the latent representation.
        """
        if not filename.endswith(".bin"):
            filename += ".bin"
        bin_path = os.path.join(
            self.trainer.default_root_dir,
            "bitstreams", filename
        )
        with Path(bin_path).open("rb") as f:
            return read_body(f)
    
    def save_recon_imgs(self, imgs: Tensor, filename: str):
        """Save the reconstructed images to a file.

        Args:
            imgs (Tensor): The images to be saved. The shape is (N, C, H, W) and the value is in [0, 1].
            filename (str): The name of the file to save the images.
        """
        if not filename.endswith(".png"):
            filename += ".png"
        img_path = os.path.join(
            self.trainer.default_root_dir, 
            "recon_imgs",
            filename
        )
        os.makedirs(os.path.dirname(img_path), exist_ok=True)
        save_image(imgs, img_path)
        
    
    def load_state_dict(self, state_dict, strict = True, assign = False):
        for name, module in self.named_modules():
            if not any(x.startswith(name) for x in state_dict.keys()):
                continue

            if isinstance(module, EntropyBottleneck):
                update_registered_buffers(
                    module,
                    name,
                    ["_quantized_cdf", "_offset", "_cdf_length"],
                    state_dict,
                    policy="resize"
                )

            if isinstance(module, GaussianConditional):
                update_registered_buffers(
                    module,
                    name,
                    ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
                    state_dict,
                    policy="resize"
                )

        return nn.Module.load_state_dict(self, state_dict, strict=strict)
    
    def _filter_keys(self, key: str, include: List[str] = None, exclude: List[str] = None) -> bool:
        if include is not None:
            if isinstance(include, str):
                include = [include]
            assert isinstance(include, list), "include must be a string or a list of strings."
            for i in include:
                if re.match(i, key):
                    return True
            return False
        
        if exclude is not None:
            if isinstance(exclude, str):
                exclude = [exclude]
            assert isinstance(exclude, list), "exclude must be a string or a list of strings."
            for e in exclude:
                if re.match(e, key):
                    return False
                
        return True
            
    def state_dict(self, *args, **kwargs):
        state_dict = super().state_dict(*args, **kwargs)
        filtered_state_dict = {}
        for k, v in state_dict.items():
            if self._filter_keys(k, exclude=[r"metrics_collector.*"]):
                filtered_state_dict[k] = v
        return filtered_state_dict