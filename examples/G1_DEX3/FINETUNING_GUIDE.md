# GR00T N1.6 Fine-tuning — Unitree G1 + DEX3 Hand

Diese Anleitung beschreibt, wie das Fine-tuning des GR00T N1.6 Modells auf den G1+DEX3-Datensatz
gestartet, beobachtet und validiert wird.

---

## Inhaltsverzeichnis

1. [Voraussetzungen](#1-voraussetzungen)
2. [Fine-tuning starten](#2-fine-tuning-starten)
3. [Training beobachten](#3-training-beobachten)
4. [Konvergenz validieren](#4-konvergenz-validieren)
5. [Policy testen (Inference)](#5-policy-testen-inference)
6. [Häufige Probleme](#6-häufige-probleme)

---

## 1. Voraussetzungen

### 1.1 Modellgewichte herunterladen

```bash
huggingface-cli download nvidia/GR00T-N1.6-3B \
    --local-dir /data/models/GR00T-N1.6-3B
```

> **Hinweis:** Die Modellgewichte sind ~6 GB. Einmalig herunterladen, dann lokal verfügbar.

### 1.2 Datensatz bereitstellen

Der `G1_Dex3_BlockStacking_Dataset` muss konvertiert und mit `meta/modality.json` versehen sein.
Wenn das noch nicht erledigt ist:

```bash
cd /app/Groot-1.6

# 1. Dataset herunterladen
huggingface-cli download unitreerobotics/G1_Dex3_BlockStacking_Dataset \
    --repo-type dataset \
    --local-dir /data/unitreerobotics/G1_Dex3_BlockStacking_Dataset

# 2. Von LeRobot v3.0 → v2.1 konvertieren
/usr/bin/python3 scripts/lerobot_conversion/convert_v3_to_v2_standalone.py \
    --repo-id unitreerobotics/G1_Dex3_BlockStacking_Dataset \
    --root /data

# 3. GR00T-Metadaten hinzufügen
cp examples/G1_DEX3/modality_4cam.json \
   /data/unitreerobotics/G1_Dex3_BlockStacking_Dataset/meta/modality.json
```

### 1.3 Ausgabeverzeichnis anlegen

```bash
mkdir -p /data/g1_dex3_finetune/blockstacking
```

### 1.4 Umgebung aktivieren

Alle Befehle in diesem Guide werden aus `/app/Groot-1.6` ausgeführt.
Das `uv`-Environment wird automatisch durch `uv run` aktiviert.

```bash
cd /app/Groot-1.6
```

---

## 2. Fine-tuning starten

### 2.1 Minimaler Start (1 GPU, ohne W&B)

```bash
cd /app/Groot-1.6

CUDA_VISIBLE_DEVICES=0 uv run python gr00t/experiment/launch_finetune.py \
    --base_model_path /data/models/GR00T-N1.6-3B \
    --dataset_path /data/unitreerobotics/G1_Dex3_BlockStacking_Dataset \
    --embodiment_tag new_embodiment \
    --modality_config_path examples/G1_DEX3/g1_dex3_config.py \
    --output_dir /data/g1_dex3_finetune/blockstacking \
    --num_gpus 1 \
    --max_steps 20000 \
    --save_steps 2000 \
    --global_batch_size 16
```

> **RTX 4070 Laptop (8 GB VRAM):** `--global_batch_size 16` ist der empfohlene Startwert.
> Bei OOM-Fehlern auf `8` reduzieren.

### 2.2 Empfohlener Start (mit allen relevanten Parametern)

```bash
cd /app/Groot-1.6

CUDA_VISIBLE_DEVICES=0 uv run python gr00t/experiment/launch_finetune.py \
    --base_model_path         /data/models/GR00T-N1.6-3B \
    --dataset_path            /data/unitreerobotics/G1_Dex3_BlockStacking_Dataset \
    --embodiment_tag          new_embodiment \
    --modality_config_path    examples/G1_DEX3/g1_dex3_config.py \
    --output_dir              /data/g1_dex3_finetune/blockstacking \
    --experiment_name         g1_dex3_blockstacking_v1 \
    --num_gpus                1 \
    --max_steps               20000 \
    --save_steps              2000 \
    --save_total_limit        10 \
    --global_batch_size       16 \
    --learning_rate           1e-4 \
    --weight_decay            1e-5 \
    --warmup_ratio            0.05 \
    --dataloader_num_workers  4 \
    --shard_size              1024 \
    --episode_sampling_rate   0.1 \
    --num_shards_per_epoch    50000 \
    --color_jitter_params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
    --tune_diffusion_model \
    --tune_projector
```

### 2.3 Parameter-Erklärung (DEX3-spezifisch)

| Parameter | Wert | Begründung |
|---|---|---|
| `--embodiment_tag new_embodiment` | `new_embodiment` | Pflicht für eigene Konfigurationen außerhalb der Pretrain-Tags |
| `--modality_config_path` | `examples/G1_DEX3/g1_dex3_config.py` | Registriert die 28-Dim G1+DEX3 Modality-Config |
| `--tune_diffusion_model` | `True` (Standard) | Den Action-Decoder für DEX3 anpassen — wichtigster tunable Teil |
| `--tune_projector` | `True` (Standard) | Multimodale Projektion für neue Embodiment-Topologie anpassen |
| `--tune_llm` | `False` (Standard) | Sprachverständnis eingefroren lassen — spart VRAM, kein Nutzen für diese Task |
| `--tune_visual` | `False` (Standard) | Visual Encoder eingefroren lassen — Bildverständnis ist bereits gut |
| `--color_jitter_params …` | `b=0.3 c=0.4 s=0.5 h=0.08` | **Bild-Augmentierung / Domain-Randomization** (Helligkeit/Kontrast/Sättigung/Farbton) gegen den Sim-zu-Real-Domain-Gap. Weglassen ⇒ Modell-Default-Jitter; explizit `0` ⇒ keine Augmentierung |
| `--random_rotation_angle` | *(aus)* | Optionale Rotations-Augmentierung der Eingabebilder (max. Winkel in Grad) |
| `--state_dropout_prob` | `0.0` | Optionaler Dropout auf den State-Inputs (Regularisierung) |
| `--global_batch_size 16` | 16 | Passt in 8 GB VRAM; erhöhe auf 32 bei mehr VRAM |
| `--max_steps 20000` | 20000 | Bei 301 Episoden (eine Aufgabe) sättigt BC früh; 20k konvergieren sauber. Mehr Schritte memorieren v. a. und verschärfen den Sim-Domain-Gap |
| `--save_steps 2000` | 2000 | Alle 2000 Steps ein Checkpoint — mit Limit 10 ergibt das gleichmäßige Abdeckung über den ganzen Lauf |
| `--save_total_limit 10` | 10 | Bis zu 10 Checkpoints behalten — Basis für die Open-Loop-Checkpoint-Auswahl |

> **Projekt-Wrapper (Env-Vars statt roher CLI):** Im Container ruft `run_finetuning.sh` diesen
> Befehl auf und exponiert die wichtigsten Schalter als Umgebungsvariablen — u. a.
> `USE_AUGMENTATION` (steuert die `--color_jitter_params` oben), `TRAIN_TEST_SPLIT` (80/20-Split,
> der vor dem Start `meta/info.json` patcht) und die Steps. Vollständige Referenz:
> [`docs/training/env-vars.md`](../../../../docs/training/env-vars.md).
>
> **RL ist KEIN Flag hier:** `launch_finetune.py` macht ausschließlich Behavior Cloning. Das
> RL-Fine-tuning (FPO) ist ein eigener Pfad im Sim-Image
> ([`Simulation/g1_dex3_sim/rl_finetune.py`](../../../../Simulation/g1_dex3_sim/rl_finetune.py)),
> nicht über diese CLI erreichbar — siehe [RL-Plan](../../../../docs/weiterfuehrend/reinforcement-learning-plan.md).

### 2.4 Mit W&B Logging

```bash
# Einmalig einloggen
uv run wandb login

# Fine-tuning mit W&B
CUDA_VISIBLE_DEVICES=0 uv run python gr00t/experiment/launch_finetune.py \
    --base_model_path      /data/models/GR00T-N1.6-3B \
    --dataset_path         /data/unitreerobotics/G1_Dex3_BlockStacking_Dataset \
    --embodiment_tag       new_embodiment \
    --modality_config_path examples/G1_DEX3/g1_dex3_config.py \
    --output_dir           /data/g1_dex3_finetune/blockstacking \
    --experiment_name      g1_dex3_blockstacking_v1 \
    --wandb_project        gr00t-g1-dex3 \
    --use_wandb \
    --num_gpus 1 \
    --max_steps 20000 \
    --global_batch_size 16
```

### 2.5 Im Hintergrund laufen lassen

```bash
nohup uv run python gr00t/experiment/launch_finetune.py \
    --base_model_path      /data/models/GR00T-N1.6-3B \
    --dataset_path         /data/unitreerobotics/G1_Dex3_BlockStacking_Dataset \
    --embodiment_tag       new_embodiment \
    --modality_config_path examples/G1_DEX3/g1_dex3_config.py \
    --output_dir           /data/g1_dex3_finetune/blockstacking \
    --num_gpus 1 \
    --max_steps 20000 \
    --global_batch_size 16 \
    > /data/g1_dex3_finetune/train.log 2>&1 &

echo "Training PID: $!"
```

Logs verfolgen:
```bash
tail -f /data/g1_dex3_finetune/train.log
```

---

## 3. Training beobachten

### 3.1 Log-Ausgabe verstehen

Das Training gibt regelmäßig folgende Zeilen aus:

```
[INFO] Step 1000/20000 | loss: 0.0842 | lr: 9.8e-05 | grad_norm: 1.23 | time/step: 2.1s
[INFO] Saving checkpoint to /data/g1_dex3_finetune/blockstacking/checkpoint-1000
```

**Wichtige Metriken:**

| Metrik | Was sie bedeutet | Erwarteter Verlauf |
|---|---|---|
| `loss` | Diffusion-Loss des Action-Decoders | Fällt von ~0.15 auf ~0.02–0.05 |
| `lr` | Aktuelle Learning Rate (mit Warmup) | Steigt 5% lang, dann konstant |
| `grad_norm` | Betrag des Gradienten | Sollte < 5.0 bleiben; Spitzen sind normal |
| `time/step` | Sekunden pro Trainingsschritt | ~2–4s auf RTX 4070 |

### 3.2 GPU-Auslastung beobachten

In einem separaten Terminal:

```bash
# Alle 2 Sekunden aktualisieren
watch -n 2 nvidia-smi

# Nur relevante Zeilen
watch -n 2 'nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv'
```

**Erwartete Werte auf RTX 4070 Laptop (8 GB):**

| Messgröße | Erwartung | Warnsignal |
|---|---|---|
| GPU-Auslastung | 85–98% | < 50%: Datenladen zu langsam |
| VRAM-Nutzung | 6.5–7.5 GB | > 7.8 GB: OOM-Risiko |
| Temperatur | 70–85°C | > 90°C: Throttling möglich |

### 3.3 Checkpoints prüfen

```bash
# Verfügbare Checkpoints anzeigen
ls -lt /data/g1_dex3_finetune/blockstacking/ | grep checkpoint

# Trainingsfortschritt aus dem letzten Checkpoint lesen
python3 -c "
import json, pathlib
ckpt_dir = sorted(pathlib.Path('/data/g1_dex3_finetune/blockstacking').glob('checkpoint-*'))[-1]
state = json.loads((ckpt_dir / 'trainer_state.json').read_text())
log = state['log_history']
print(f'Letzter Checkpoint: {ckpt_dir.name}')
print(f'Schritte: {log[-1][\"step\"]}')
print(f'Aktueller Loss: {log[-1].get(\"loss\", \"N/A\")}')
print()
print('Loss-Verlauf (alle 1000 Steps):')
for entry in log[::10]:
    step = entry.get(\"step\", \"?\")
    loss = entry.get(\"loss\", \"?\")
    print(f'  Step {step:6d}: loss = {loss}')
"
```

### 3.4 TensorBoard starten (optional)

```bash
uv run tensorboard --logdir /data/g1_dex3_finetune/blockstacking --port 6006 &
# Dann im Browser: http://localhost:6006
```

---

## 4. Konvergenz validieren

### 4.1 Loss-Kurve beurteilen

```python
# loss_plot.py — in /app/Groot-1.6 ausführen
import json
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

output_dir = pathlib.Path("/data/g1_dex3_finetune/blockstacking")
ckpts = sorted(output_dir.glob("checkpoint-*"))
if not ckpts:
    raise FileNotFoundError("Keine Checkpoints gefunden.")

state = json.loads((ckpts[-1] / "trainer_state.json").read_text())
log = state["log_history"]

steps = [e["step"] for e in log if "loss" in e]
losses = [e["loss"] for e in log if "loss" in e]

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(steps, losses, lw=1.2)
ax.set_xlabel("Training Steps")
ax.set_ylabel("Diffusion Loss")
ax.set_title("G1 + DEX3 — Fine-tuning Loss")
ax.set_yscale("log")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("/data/g1_dex3_finetune/loss_curve.png", dpi=150)
print("Gespeichert: /data/g1_dex3_finetune/loss_curve.png")
print(f"Start-Loss: {losses[0]:.4f} → End-Loss: {losses[-1]:.4f}")
```

```bash
/usr/bin/python3 /data/g1_dex3_finetune/loss_plot.py
```

**Bewertungskriterien:**

| Verlauf | Bedeutung | Maßnahme |
|---|---|---|
| Monoton fallend, flacht ab | Gute Konvergenz | Checkpoint kurz vor dem Plateau verwenden |
| Sehr flach von Anfang an | Learning Rate zu niedrig | Erhöhe auf `2e-4` und neu starten |
| Starkes Auf/Ab (Oszillation) | Learning Rate zu hoch | Senke auf `5e-5` |
| Plateau > 0.10 nach 20k Steps | Unteranpassung | `--tune_llm` oder `--tune_visual` aktivieren |
| Anstieg nach einem Minimum | Überanpassung | Früheren Checkpoint verwenden |

### 4.2 Open-Loop Evaluation (Offline-Validierung)

Ohne physischen Roboter: Vorhersagen auf gesehenen Datensatz-Episoden vergleichen.

```python
# validate_openloop.py — in /app/Groot-1.6 ausführen
import sys, pathlib
sys.path.insert(0, ".")

import numpy as np
import torch
from examples.G1_DEX3.g1_dex3_config import g1_dex3_4cam_config
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy

# Checkpoint auswählen
CHECKPOINT = "/data/g1_dex3_finetune/blockstacking/checkpoint-20000"
DATASET    = "/data/unitreerobotics/G1_Dex3_BlockStacking_Dataset"
N_EPISODES = 10   # Wie viele Episoden auswerten
N_STEPS    = 50   # Schritte pro Episode

policy = Gr00tPolicy(
    model_path=CHECKPOINT,
    embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
    device="cuda",
    strict=True,
)
modality_cfg = policy.get_modality_config()

dataset = LeRobotEpisodeLoader(
    dataset_path=DATASET,
    modality_configs=modality_cfg,
    video_backend="torchvision_av",
)

arm_errors, dex3_errors = [], []

for ep_idx in range(N_EPISODES):
    episode = dataset[ep_idx]
    ep_arm, ep_dex3 = [], []

    for step_idx in range(N_STEPS):
        step = extract_step_data(
            episode,
            step_index=step_idx,
            modality_configs=modality_cfg,
            embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
            allow_padding=True,
        )

        obs = {
            "video":  {k: np.stack(step.images[k])[None] for k in step.images},
            "state":  {k: step.states[k][None]           for k in step.states},
            "language": {
                modality_cfg["language"].modality_keys[0]: [[step.text]]
            },
        }

        pred_action, _ = policy.get_action(obs)

        # Ersten vorhergesagten Schritt mit Ground-Truth vergleichen
        for key in step.actions:
            gt   = step.actions[key][0]       # (dim,) Ground-Truth Step 0
            pred = pred_action[key][0, 0, :]  # (dim,) Prediction Step 0

            mae = float(np.abs(gt - pred).mean())
            if "dex3" in key or "hand" in key.lower():
                ep_dex3.append(mae)
            else:
                ep_arm.append(mae)

    arm_errors.append(np.mean(ep_arm))
    dex3_errors.append(np.mean(ep_dex3))
    print(f"Episode {ep_idx:3d} | Arm MAE: {arm_errors[-1]:.4f} rad | DEX3 MAE: {dex3_errors[-1]:.4f} rad")

print()
print(f"=== Zusammenfassung ({N_EPISODES} Episoden) ===")
print(f"Arm  MAE: {np.mean(arm_errors):.4f} ± {np.std(arm_errors):.4f} rad")
print(f"DEX3 MAE: {np.mean(dex3_errors):.4f} ± {np.std(dex3_errors):.4f} rad")
```

```bash
cd /app/Groot-1.6 && uv run --active python3 /app/Groot-1.6/validate_openloop.py
```

**Richtwerte für MAE (Mean Absolute Error):**

| Gruppe | Gut | Akzeptabel | Schlecht |
|---|---|---|---|
| **Arm** (7 DOF, ~±π rad) | < 0.05 rad | 0.05–0.15 rad | > 0.15 rad |
| **DEX3 Hand** (7 DOF, ~±1.5 rad) | < 0.03 rad | 0.03–0.10 rad | > 0.10 rad |

> DEX3-Gelenke haben kleinere Winkelbereiche als Arm-Gelenke — daher sind absolute Fehler
> tendenziell kleiner, aber die relative Bedeutung höher (z.B. 0.05 rad bei einem Finger ≈ ~3°).

### 4.3 Gelenktrajektorien visualisieren

```python
# plot_trajectories.py — in /app/Groot-1.6 ausführen
import sys
sys.path.insert(0, ".")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from examples.G1_DEX3.g1_dex3_config import g1_dex3_4cam_config
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy

CHECKPOINT = "/data/g1_dex3_finetune/blockstacking/checkpoint-20000"
DATASET    = "/data/unitreerobotics/G1_Dex3_BlockStacking_Dataset"
EPISODE    = 0
MAX_STEPS  = 200

DEX3_LEFT_NAMES  = ["Thumb0","Thumb1","Thumb2","Middle0","Middle1","Index0","Index1"]
DEX3_RIGHT_NAMES = ["Thumb0","Thumb1","Thumb2","Index0","Index1","Middle0","Middle1"]

policy = Gr00tPolicy(
    model_path=CHECKPOINT,
    embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
    device="cuda",
    strict=True,
)
modality_cfg = policy.get_modality_config()

dataset = LeRobotEpisodeLoader(
    dataset_path=DATASET,
    modality_configs=modality_cfg,
    video_backend="torchvision_av",
)
episode = dataset[EPISODE]

gt_dex3l, pred_dex3l = [], []
gt_dex3r, pred_dex3r = [], []

for step_idx in range(min(MAX_STEPS, len(episode))):
    step = extract_step_data(
        episode, step_index=step_idx, modality_configs=modality_cfg,
        embodiment_tag=EmbodimentTag.NEW_EMBODIMENT, allow_padding=True,
    )
    obs = {
        "video":    {k: np.stack(step.images[k])[None] for k in step.images},
        "state":    {k: step.states[k][None]           for k in step.states},
        "language": {modality_cfg["language"].modality_keys[0]: [[step.text]]},
    }
    pred, _ = policy.get_action(obs)

    gt_dex3l.append(step.actions["left_dex3"][0])
    gt_dex3r.append(step.actions["right_dex3"][0])
    pred_dex3l.append(pred["left_dex3"][0, 0, :])
    pred_dex3r.append(pred["right_dex3"][0, 0, :])

gt_dex3l   = np.array(gt_dex3l)
pred_dex3l = np.array(pred_dex3l)
gt_dex3r   = np.array(gt_dex3r)
pred_dex3r = np.array(pred_dex3r)
steps = np.arange(len(gt_dex3l))

fig, axes = plt.subplots(7, 2, figsize=(14, 20), sharey=False)
fig.suptitle(f"DEX3 Hand — Ground-Truth vs. Vorhersage (Episode {EPISODE})", fontsize=13)

for i in range(7):
    # Linke Hand
    ax = axes[i, 0]
    ax.plot(steps, gt_dex3l[:, i],   label="GT",   color="steelblue", lw=1.5)
    ax.plot(steps, pred_dex3l[:, i], label="Pred", color="tomato",    lw=1.0, ls="--")
    ax.set_title(f"Links — {DEX3_LEFT_NAMES[i]}", fontsize=9)
    ax.set_ylabel("rad")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    # Rechte Hand
    ax = axes[i, 1]
    ax.plot(steps, gt_dex3r[:, i],   label="GT",   color="steelblue", lw=1.5)
    ax.plot(steps, pred_dex3r[:, i], label="Pred", color="tomato",    lw=1.0, ls="--")
    ax.set_title(f"Rechts — {DEX3_RIGHT_NAMES[i]}", fontsize=9)
    ax.set_ylabel("rad")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

axes[-1, 0].set_xlabel("Timestep")
axes[-1, 1].set_xlabel("Timestep")
fig.tight_layout()
fig.savefig("/data/g1_dex3_finetune/dex3_trajectories.png", dpi=150)
print("Gespeichert: /data/g1_dex3_finetune/dex3_trajectories.png")
```

```bash
cd /app/Groot-1.6 && uv run --active python3 /app/Groot-1.6/plot_trajectories.py
```

**Was im Plot gut aussieht:**
- Predictions folgen dem GT-Verlauf mit kleiner Verzögerung (< 3 Frames)
- Keine Sprünge oder Sättigung an Gelenklimits
- Finger-Öffnung und -Schließung werden korrekt reproduziert

---

## 5. Policy testen (Inference)

### 5.1 Inference-Server starten

```bash
cd /app/Groot-1.6

uv run python gr00t/eval/run_gr00t_server.py \
    --model_path           /data/g1_dex3_finetune/blockstacking/checkpoint-20000 \
    --embodiment_tag       new_embodiment \
    --modality_config_path examples/G1_DEX3/g1_dex3_config.py \
    --device               cuda \
    --host                 0.0.0.0 \
    --port                 5555 \
    --strict               True
```

Erfolgreicher Start gibt aus:
```
Starting GR00T inference server...
  Embodiment tag: NEW_EMBODIMENT
  Model path: /data/g1_dex3_finetune/blockstacking/checkpoint-20000
  Device: cuda
  Host: 0.0.0.0
  Port: 5555
Server is ready and listening on tcp://0.0.0.0:5555
```

### 5.2 Policy-Client verbinden und Action anfordern

```python
# test_client.py
import sys
sys.path.insert(0, "/app/Groot-1.6")

import numpy as np
from gr00t.policy.server_client import PolicyClient

# Verbinden
client = PolicyClient(host="localhost", port=5555, timeout_ms=15000)

if not client.ping():
    raise RuntimeError("Server nicht erreichbar!")
print("Server verbunden.")

# Dummy-Observation für G1 + DEX3 (4-Kamera-Setup)
# Ersetze diese Werte mit echten Roboter-Daten
obs = {
    "video": {
        "cam_left_high":  np.zeros((1, 1, 480, 640, 3), dtype=np.uint8),
        "cam_right_high": np.zeros((1, 1, 480, 640, 3), dtype=np.uint8),
        "cam_left_wrist": np.zeros((1, 1, 480, 640, 3), dtype=np.uint8),
        "cam_right_wrist":np.zeros((1, 1, 480, 640, 3), dtype=np.uint8),
    },
    "state": {
        # Aktuelle Gelenkzustände des Roboters (in Radiant)
        "left_arm":   np.zeros((1, 1, 7),  dtype=np.float32),
        "right_arm":  np.zeros((1, 1, 7),  dtype=np.float32),
        "left_dex3":  np.zeros((1, 1, 7),  dtype=np.float32),
        "right_dex3": np.zeros((1, 1, 7),  dtype=np.float32),
    },
    "language": {
        "annotation.human.task_description": [["stack three block"]]
    },
}

action, info = client.get_action(obs)

print("\nPredicted Actions:")
for key, val in action.items():
    print(f"  {key}: shape={val.shape}, dtype={val.dtype}")
    print(f"    Erster Schritt: {val[0, 0, :].round(4)}")
```

```bash
python3 /app/Groot-1.6/test_client.py
```

**Erwartete Ausgabe:**
```
Server verbunden.

Predicted Actions:
  left_arm:   shape=(1, 16, 7), dtype=float32
    Erster Schritt: [-0.0023  0.0041  ...]
  right_arm:  shape=(1, 16, 7), dtype=float32
  left_dex3:  shape=(1, 16, 7), dtype=float32
  right_dex3: shape=(1, 16, 7), dtype=float32
```

> `(1, 16, 7)` = Batch × Action-Chunk (16 Schritte) × Joints (7)

### 5.3 Replay-Mode: Datensatz-Aktionen zurückspielen

Ohne Modell, zur Verifikation des Datensatz-Setups:

```bash
cd /app/Groot-1.6

uv run python gr00t/eval/run_gr00t_server.py \
    --dataset_path         /data/unitreerobotics/G1_Dex3_BlockStacking_Dataset \
    --embodiment_tag       new_embodiment \
    --modality_config_path examples/G1_DEX3/modality_4cam.json \
    --port                 5556
```

Dann auf der Client-Seite:
```python
client = PolicyClient(host="localhost", port=5556)
client.reset(options={"episode_index": 0})  # Episode 0 abspielen
action, _ = client.get_action(obs)
```

---

## 6. Häufige Probleme

### CUDA Out of Memory (OOM)

```
RuntimeError: CUDA out of memory.
```

**Lösung:** `--global_batch_size` halbieren. Reihenfolge versuchen: 16 → 8 → 4.
Alternativ `--num_shards_per_epoch 25000` setzen (weniger Daten pro Epoch im RAM).

---

### Modality-Config nicht gefunden

```
FileNotFoundError: Modality config path does not exist
```

**Lösung:** Pfad muss **relativ zum aktuellen Verzeichnis** oder absolut sein.
Immer aus `/app/Groot-1.6` starten:

```bash
cd /app/Groot-1.6  # Wichtig!
uv run python gr00t/experiment/launch_finetune.py \
    --modality_config_path examples/G1_DEX3/g1_dex3_config.py ...
```

---

### Annotationsspalte nicht gefunden

```
KeyError: annotation.human.task_description not found
```

**Ursache:** Die `meta/modality.json` fehlt oder hat einen falschen `original_key`.

**Lösung:**
```bash
# Prüfen ob modality.json vorhanden ist
cat /data/unitreerobotics/G1_Dex3_BlockStacking_Dataset/meta/modality.json

# Falls nicht: kopieren
cp /app/Groot-1.6/examples/G1_DEX3/modality_4cam.json \
   /data/unitreerobotics/G1_Dex3_BlockStacking_Dataset/meta/modality.json
```

---

### Loss konvergiert nicht (bleibt > 0.10)

**Mögliche Ursachen und Lösungen:**

1. **Learning Rate zu niedrig** → `--learning_rate 2e-4` versuchen
2. **Batch zu klein** → `--global_batch_size 32` (falls VRAM reicht)
3. **Zu wenige Steps** → `--max_steps 50000`
4. **Visual Encoder eingefroren** → `--tune_visual` hinzufügen (braucht mehr VRAM)

---

### Inference: Actions sind konstant Null oder rauschen stark

**Ursache:** Falsche State-Normalisierung oder falscher Checkpoint geladen.

**Diagnose:**
```python
# Checkpoint-Metadaten prüfen
import json, pathlib
ckpt = pathlib.Path("/data/g1_dex3_finetune/blockstacking/checkpoint-20000")
state = json.loads((ckpt / "trainer_state.json").read_text())
print("Trainierte Steps:", state["global_step"])
print("Letzter Loss:", state["log_history"][-1].get("loss", "?"))
```

**Lösung:** Checkpoint mit niedrigstem Loss verwenden, nicht zwingend den letzten.

---

### Datenladen langsam (GPU-Auslastung < 50%)

```bash
# Mehr Worker
--dataloader_num_workers 8

# Kleinere Shards (weniger Initialisierungszeit)
--shard_size 512
```
