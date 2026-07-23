# Spot MobilityGen → Cosmos Transfer 2.5

Companion files for this YouTube video:

**[How I Generate Thousands of Robotics Training Dataset in Minutes | NVIDIA Cosmos and Isaac Sim](https://www.youtube.com/watch?v=9Uch931cDx8)**

This repo is the **companion material** from the YouTube video, which covers generating synthetic data with MobilityGen and augmenting it with Cosmos Transfer 2.5 into visually diverse variants (low-light, cold storage, disaster recovery) while preserving scene structure and robot trajectories.

> These assets are meant to be used **inside** [Cosmos-Transfer2.5](https://github.com/nvidia-cosmos/cosmos-transfer2.5). Clone Transfer, set it up, place this folder under `assets/`, then run inference from the Transfer repo root.

## What’s in this repo

| Path | Role |
| --- | --- |
| `replays_to_videos.py` | Converts MobilityGen replay image sequences → RGB / depth / seg mp4s |
| `spot.json` | Low-light / dark warehouse prompt + controls |
| `spot_cold_facility.json` | Cold-storage warehouse |
| `spot_disaster_recovery.json` | Disaster-recovery warehouse |
| `spot_rgb*.mp4` | Sample RGB inputs from MobilityGen |
| `seg/` | Segmentation control videos |
| `depth/` | Depth videos (optional extra control) |

---

## Convert MobilityGen replays to videos

Install Python deps and make sure **ffmpeg** is on your `PATH` (e.g. `sudo apt install ffmpeg`):

```bash
python replays_to_videos.py ./path/to/replay_folder ./path/to/output_folder
```

---

## Set up Cosmos Transfer 2.5

Follow the official documentation:

- [Cosmos-Transfer2.5 repo](https://github.com/nvidia-cosmos/cosmos-transfer2.5)
- [Setup guide](https://github.com/nvidia-cosmos/cosmos-transfer2.5/blob/main/docs/setup.md)

You’ll need a capable NVIDIA GPU (the video uses an **H100 80GB** via NVIDIA Brev).

---

## Run inference

From the **Cosmos Transfer repo root**, each JSON defines the input RGB, optional controls, weights, and the text prompt for the visual transform:

```bash
# Dark / low-light warehouse
python examples/inference.py \
  -i assets/spot_mobilitygen_example/spot.json \
  -o outputs/spot_dark_warehouse

# Cold storage
python examples/inference.py \
  -i assets/spot_mobilitygen_example/spot_cold_facility.json \
  -o outputs/spot_cold_warehouse

# Disaster recovery
python examples/inference.py \
  -i assets/spot_mobilitygen_example/spot_disaster_recovery.json \
  -o outputs/spot_disaster_recovery
```

On the first run, Hugging Face will prompt you to accept the model licenses. Generate a read token, log in (`hf auth login`), then request access on these pages and re-run inference:

- [Cosmos-Transfer2.5-2B](https://huggingface.co/nvidia/Cosmos-Transfer2.5-2B)
- [Cosmos-Predict2.5-2B](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B)
- [Cosmos-Guardrail1](https://huggingface.co/nvidia/Cosmos-Guardrail1)
