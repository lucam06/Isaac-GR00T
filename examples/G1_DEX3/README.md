# GR00T N1.6 — Unitree G1 + DEX3 Dexterous Hand

> **Branch `luca/g1-dex3-n17`:** dieser Branch setzt auf GR00T **N1.7** (Upstream `main`, Cosmos-Reason2-2B/Qwen3-VL-Backbone, Python 3.12) auf. Das G1_DEX3-Embodiment, die Modality-JSONs, der v3→v2-Konverter und der Train/Test-Split sind unverändert vom N1.6-Branch `luca/g1-dex3` übernommen. Die Texte unten stammen aus der N1.6-Zeit; wo „N1.6" steht, gilt auf diesem Branch N1.7 (Basis-Modell `nvidia/GR00T-N1.7-3B`).

Fine-tuning configuration for the Unitree G1 humanoid robot equipped with **DEX3 hands**
(3-finger, 7 DOF per hand). Uses `NEW_EMBODIMENT` tag and the official
`unitreerobotics/G1_Dex3_*` datasets from HuggingFace.

## DEX3 Hand — Joint Layout

Each hand has **7 degrees of freedom**:

| Index (left) | Joint name          | Index (right) | Joint name           |
|:---:|---|:---:|---|
| 14 | kLeftHandThumb0     | 21 | kRightHandThumb0     |
| 15 | kLeftHandThumb1     | 22 | kRightHandThumb1     |
| 16 | kLeftHandThumb2     | 23 | kRightHandThumb2     |
| 17 | kLeftHandMiddle0    | 24 | kRightHandIndex0     |
| 18 | kLeftHandMiddle1    | 25 | kRightHandIndex1     |
| 19 | kLeftHandIndex0     | 26 | kRightHandMiddle0    |
| 20 | kLeftHandIndex1     | 27 | kRightHandMiddle1    |

> Note: right hand has Index and Middle swapped vs. left — this matches the raw
> `unitreerobotics` dataset ordering.

Full 28-dim state/action vector:

```
[0:7]   left_arm   — ShoulderPitch/Roll/Yaw, Elbow, WristRoll/Pitch/Yaw
[7:14]  right_arm  — ShoulderPitch/Roll/Yaw, Elbow, WristRoll/Pitch/Yaw
[14:21] left_dex3  — Thumb0/1/2, Middle0/1, Index0/1
[21:28] right_dex3 — Thumb0/1/2, Index0/1, Middle0/1
```

## Available Datasets

All datasets are from `unitreerobotics` on HuggingFace, Apache 2.0 license,
collected via AVP teleoperation on a real G1 robot.

### 4-camera datasets (use `modality_4cam.json`)

| Dataset | Task | Episodes |
|---|---|:---:|
| `unitreerobotics/G1_Dex3_BlockStacking_Dataset`     | Stack blocks           | 301 |
| `unitreerobotics/G1_Dex3_CameraPackaging_Dataset`   | Package camera gear    | 201 |
| `unitreerobotics/G1_Dex3_GraspSquare_Dataset`       | Grasp square object    | 301 |
| `unitreerobotics/G1_Dex3_ObjectPlacement_Dataset`   | Precise placement      | 210 |
| `unitreerobotics/G1_Dex3_ToastedBread_Dataset`      | Handle toasted bread   | 418 |

Cameras: `cam_left_high`, `cam_right_high`, `cam_left_wrist`, `cam_right_wrist`

### 2-camera datasets (use `modality_2cam.json`)

| Dataset | Task | Episodes |
|---|---|:---:|
| `unitreerobotics/G1_Dex3_PickApple_Dataset`   | Pick apple (delicate)  | 201 |
| `unitreerobotics/G1_Dex3_PickBottle_Dataset`  | Pick bottle            | 202 |
| `unitreerobotics/G1_Dex3_PickCharger_Dataset` | Grasp charger          | 148 |
| `unitreerobotics/G1_Dex3_PickDoll_Dataset`    | Pick soft doll         | 286 |
| `unitreerobotics/G1_Dex3_PickGum_Dataset`     | Pick small object      | 187 |
| `unitreerobotics/G1_Dex3_PickSnack_Dataset`   | Pick snack item        | 239 |
| `unitreerobotics/G1_Dex3_PickTissue_Dataset`  | Pick tissue box        | 202 |
| `unitreerobotics/G1_Dex3_Pouring_Dataset`     | Pour liquid            | 326 |

Cameras: `cam_left_high`, `cam_right_high`

## Quick Start

### 1. Download a dataset

```bash
huggingface-cli download unitreerobotics/G1_Dex3_ToastedBread_Dataset \
    --repo-type dataset \
    --local-dir /data/g1_dex3_toasted_bread
```

### 2. Fine-tune (4-camera example)

```bash
cd /app/Groot-1.6

export NUM_GPUS=1
CUDA_VISIBLE_DEVICES=0 uv run python gr00t/experiment/launch_finetune.py \
    --base-model-path nvidia/GR00T-N1.6-3B \
    --data-config examples/G1_DEX3/modality_4cam.json \
    --dataset-path /data/g1_dex3_toasted_bread \
    --embodiment-tag new_embodiment \
    --output-dir /tmp/g1_dex3_finetune \
    --num-gpus ${NUM_GPUS} \
    --batch-size 32 \
    --max-steps 30000 \
    --embodiment-config-module examples.G1_DEX3.g1_dex3_config
```

For a 2-camera dataset, replace `modality_4cam.json` with `modality_2cam.json`
and adjust `--dataset-path` accordingly.

### 3. Run inference server

```bash
uv run python gr00t/eval/run_gr00t_server.py \
    --model-path /tmp/g1_dex3_finetune/checkpoint-30000 \
    --embodiment-tag new_embodiment \
    --embodiment-config-module examples.G1_DEX3.g1_dex3_config
```

## Design decisions

- **Arms: `RELATIVE`** — matches the existing `UNITREE_G1` pretrained embodiment;
  relative joint deltas generalise better across initial poses.
- **DEX3 hands: `ABSOLUTE`** — DEX3 joints are commanded as direct position
  targets (radians), not incremental deltas. This is consistent with how the
  `unitreerobotics` SDK sends `HandCmd` motor commands.
- **`delta_indices=list(range(16))`** — 16-step action chunk at 30 Hz ≈ 0.53 s
  lookahead, balancing latency and smoothness for tabletop manipulation.
  Increase to 30 for tasks requiring longer-horizon planning (e.g. Pouring).
