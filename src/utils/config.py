from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union
import yaml
from pydantic import BaseModel, Field


class TrainDatasetConfig(BaseModel):
    roots: Union[str, List[str]]
    min_size: int = 512
    crop_size: int = 512


class EvalDatasetConfig(BaseModel):
    root: Union[str, List[str]]
    padding: int = 0
    min_size: int = 0


class DataConfig(BaseModel):
    batch_size: int = 4
    num_workers: int = 4
    train: Optional[TrainDatasetConfig] = None
    val: Optional[EvalDatasetConfig] = None
    test: List[EvalDatasetConfig] = Field(default_factory=list)


class RateConfig(BaseModel):
    lmbda_range: List[float]
    val_lmbda: Optional[List[float]] = None
    test_lmbda: Optional[List[float]] = None


class ModelConfig(BaseModel):
    ckpt_path: Optional[str] = None
    compressor: Dict[str, Any] = Field(default_factory=dict)
    generator: Dict[str, Any] = Field(default_factory=dict)
    rate: RateConfig
    loss: Dict[str, Any] = Field(default_factory=dict)


class TrainerConfig(BaseModel):
    mode: Literal["train", "test"] = "train"
    steps: int = 500_000
    val_interval: int = 1
    precision: Union[str, int] = "32"
    lr_g: float = 1e-4
    lr_d: float = 2e-5
    devices: List[int] = Field(default_factory=lambda: [0])
    cpu: bool = False
    save_image: bool = False


class Config(BaseModel):
    exp_name: str
    model: ModelConfig
    data: DataConfig
    trainer: TrainerConfig = Field(default_factory=TrainerConfig)


def parse_config(cfg: Any) -> Config:
    """Convert a Hydra DictConfig (or plain dict) into a validated Config."""
    if not isinstance(cfg, dict):
        from omegaconf import OmegaConf
        raw = OmegaConf.to_container(cfg, resolve=True)
    else:
        raw = dict(cfg)
    raw.pop("hydra", None)
    return Config(**raw)


def load_config(path: Union[str, Path]) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return parse_config(raw)
