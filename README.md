# UniDC

Official PyTorch implementation of the VCIP 2026 paper **"UniDC: Compression-Aware One-Step Diffusion for Efficient Variable-Rate Image Compression"**.

## 🛠️ Installation

### 1. Create Environment & Install Dependencies

```bash
conda create -n unidc python=3.10 -y
conda activate unidc
pip install -r requirements.txt
```

### 2. Build C++ Extensions (rANS & Entropy Ops)

```bash
pip install -e . --no-build-isolation
```

## 📂 Dataset Preparation

Organize your training, validation, and test datasets under the `dataset/` directory (or update the paths in `config/*.yaml`):

```text
dataset/
├── DF2K/
├── DIV2K_train/
├── DIV2K_val/
├── LSDIR/
├── CLIC2020_professional_train/
├── CLIC2020_professional_val/
├── CLIC2020_professional_test/
└── Kodak/
```

## 📦 Pretrained Models

- **UniDC (`unidc.pth`)**: Download the pretrained UniDC evaluation weights from [HuggingFace](https://huggingface.co/eternity0126/UniDC/blob/main/unidc.pth) and place it at:

  ```text
  checkpoints/unidc.pth
  ```

- **Half-Decoder (`halfDecoder.ckpt`)**: UniDC uses the channel-pruned VAE decoder from AdcSR. Please download `halfDecoder.ckpt` from the official [AdcSR repository](https://github.com/Guaishou74851/AdcSR) and place it at:

  ```text
  cache/halfDecoder/halfDecoder.ckpt
  ```

- **SD-Turbo**: Downloaded automatically from HuggingFace (`stabilityai/sd-turbo`) into `cache/` (configurable via `CACHE_DIR` in `src/utils/constant.py`).
- **DINOv2 (Stage 2 GAN training)**: Downloaded automatically via `torch.hub` into `cache/`. To load from a local clone instead, set:

  ```bash
  export DINOV2_LOCAL_PATH=/path/to/facebookresearch_dinov2_main
  ```

## 🚀 Usage

Configuration is managed by [Hydra](https://hydra.cc/) under `config/`. Any field can be overridden directly from the command line or shell scripts.

### 🏋️ Training

Stage 1 (reconstruction pretraining):

```bash
bash scripts/train_stage1.sh
```

Stage 2 (GAN fine-tuning from Stage 1 checkpoint):

```bash
bash scripts/train_stage2.sh
```

### 📊 Evaluation (Test Only)

After placing `unidc.pth` at `checkpoints/unidc.pth`, run:

```bash
bash scripts/test.sh
```

### ⚙️ CLI Overrides

You can also run `run.py` directly with Hydra overrides:

```bash
# Override GPUs, batch size, or learning rate
python run.py --config-name stage1 trainer.devices=[0,1] data.batch_size=8 trainer.lr_g=2e-4

# Override GAN weight and experiment name
python run.py --config-name stage2 exp_name=unidc_gan005 model.loss.w_gan=0.05

# Evaluate on CPU with a custom checkpoint path
python run.py --config-name test model.ckpt_path=checkpoints/unidc.pth trainer.cpu=true
```

## 🙏 Acknowledgements

This repository builds upon [CompressAI](https://github.com/InterDigitalInc/CompressAI), [AdcSR](https://github.com/Guaishou74851/AdcSR), [StableCodec](https://github.com/LuizScarlet/StableCodec), [Diffusers](https://github.com/huggingface/diffusers), and [PyTorch Lightning](https://github.com/Lightning-AI/pytorch-lightning).

## 📝 Citation

If you find this work useful for your research, please consider citing:

```bibtex
@inproceedings{li2026unidc,
  title     = {UniDC: Compression-Aware One-Step Diffusion for Efficient Variable-Rate Image Compression},
  author    = {Li, Yuxuan and Zhang, Yufeng and Dai, Wenrui and Aramvith, Supavadee and Ganokratanaa, Thittaporn and Gao, Xuesong and Yin, Haibing and Shen, Liquan and Chen, Xiping and Hou, Junhui and Lin, Weiyao},
  booktitle = {IEEE International Conference on Visual Communications and Image Processing (VCIP)},
  year      = {2026}
}
```
