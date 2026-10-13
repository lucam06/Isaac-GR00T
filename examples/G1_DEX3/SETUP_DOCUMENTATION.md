# GR00T N1.6 — Unitree G1 + DEX3 Setup-Dokumentation

Erstellt am: 2026-05-08  
Durchgeführt in: NVIDIA GR00T Docker Container (NGC)

---

## Inhaltsverzeichnis

1. [Container-Analyse](#1-container-analyse)
2. [GR00T N1.6 installieren](#2-gr00t-n16-installieren)
3. [DEX3-Kompatibilität prüfen](#3-dex3-kompatibilität-prüfen)
4. [Modality-Config erstellen](#4-modality-config-erstellen)
5. [Datensatz auf HuggingFace suchen](#5-datensatz-auf-huggingface-suchen)
6. [Datensatz vorbereiten](#6-datensatz-vorbereiten)
7. [Abweichungen vom ursprünglichen Plan](#7-abweichungen-vom-ursprünglichen-plan)
8. [Dateiübersicht](#8-dateiübersicht)
9. [Fine-tuning starten](#9-fine-tuning-starten)

---

## 1. Container-Analyse

### Was ist im Container?

Der Container basiert auf einer **NVIDIA Deep Learning Container (NGC) Lizenz** und enthält drei
vorinstallierte Pakete unter `/app/`:

| Verzeichnis | Inhalt |
|---|---|
| `/app/Isaac-GR00T/` | **GR00T N1.7** (Early Access) — NVIDIA Vision-Language-Action Modell |
| `/app/lerobot/` | HuggingFace LeRobot — Robotik-Trainings-Bibliothek |
| `/app/unitree_sdk2_python/` | Unitree SDK2 Python — Kommunikation mit Unitree-Robotern |

### Hardware und Software

| Komponente | Version |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 Laptop (8 GB VRAM) |
| CUDA | 13.1 |
| Python | 3.10.12 |
| GR00T (vorinstalliert) | N1.7 (Early Access, Paketversion 0.1.0) |

---

## 2. GR00T N1.6 installieren

### Ziel

GR00T N1.6 in `/app/Groot-1.6/` installieren, da der Nutzer explizit diese Version angefordert hat.

### Durchführung

Im vorhandenen Repository (`/app/Isaac-GR00T/`) wurden alle verfügbaren Branches geprüft:

```
n1-release
n1.5-release
n1.6-release      ← gewählt
n1.6.1-release
n1.7-release
```

```bash
git clone --branch n1.6-release --single-branch \
    https://github.com/NVIDIA/Isaac-GR00T /app/Groot-1.6
```

**Ergebnis:** N1.6 liegt unter `/app/Groot-1.6/` und ist vollständig unabhängig von N1.7.
Der README-Header bestätigt „NVIDIA Isaac GR00T N1.6".

---

## 3. DEX3-Kompatibilität prüfen

### Befund

GR00T N1.6 enthält einen vorregistrierten `UNITREE_G1` Embodiment-Tag, dessen Handkonfiguration
in [`gr00t/configs/data/embodiment_configs.py`](../../gr00t/configs/data/embodiment_configs.py) jedoch
die Hand als **binären Greifer** behandelt:

```python
# G1 hand is controlled by binary signals like a gripper
rep=ActionRepresentation.ABSOLUTE
```

Das entspricht der Standard-G1-Hand. Die **DEX3** (3-Finger, 7 DOF pro Hand) ist in keiner
vorregistrierten Konfiguration enthalten — weder in N1.6 noch in N1.7.

### Lösung

GR00T bietet explizit den `NEW_EMBODIMENT` Tag für eigene Roboter-Konfigurationen.
Die Lösung besteht darin, eine eigene Modality-Config für G1+DEX3 zu erstellen und darunter zu
registrieren.

---

## 4. Modality-Config erstellen

### DEX3 Gelenk-Architektur

Die DEX3 besitzt **7 DOF pro Hand** (14 gesamt), verifiziert über:
1. Unitree SDK2 IDL-Definitionen (`/app/unitree_sdk2_python/unitree_sdk2py/idl/unitree_hg/msg/dds_/_HandCmd_.py`)
2. `info.json` der `unitreerobotics` HuggingFace-Datensätze (Joint-Namen in `features`)

#### Vollständiger 28-Dim Action/State-Vektor

```
Indices  Gruppe       Joints
[0:7]    left_arm     kLeftShoulderPitch/Roll/Yaw, kLeftElbow, kLeftWristRoll/Pitch/Yaw
[7:14]   right_arm    kRightShoulderPitch/Roll/Yaw, kRightElbow, kRightWristRoll/Pitch/Yaw
[14:21]  left_dex3    kLeftHandThumb0/1/2, kLeftHandMiddle0/1, kLeftHandIndex0/1
[21:28]  right_dex3   kRightHandThumb0/1/2, kRightHandIndex0/1, kRightHandMiddle0/1
```

> **Hinweis:** Bei der rechten Hand sind Index und Middle im Vergleich zur linken Hand vertauscht.
> Dies ist konsistent mit dem Rohdaten-Format aller `unitreerobotics`-Datensätze.

### Action Representation

| Gruppe | Representation | Begründung |
|---|---|---|
| Arme | `RELATIVE` | Entspricht dem vorhandenen `UNITREE_G1`-Pretrain; relative Winkeländerungen generalisieren besser über unterschiedliche Ausgangsposen |
| Hände (DEX3) | `ABSOLUTE` | DEX3 wird per direktem Winkelbefehl gesteuert (`HandCmd` im Unitree SDK) |

### Erstelle Dateien

```
/app/Groot-1.6/examples/G1_DEX3/
├── g1_dex3_config.py     — Python-Config (4-Kamera & 2-Kamera Variante)
├── modality_4cam.json    — Schlüssel-Mapping für 4-Kamera-Datensätze
├── modality_2cam.json    — Schlüssel-Mapping für 2-Kamera-Datensätze
├── README.md             — Kurzanleitung
└── SETUP_DOCUMENTATION.md (diese Datei)
```

#### Zwei Kamera-Varianten

Beim Durchsuchen der HuggingFace-Datensätze zeigte sich, dass die `unitreerobotics`-Datensätze in
zwei Kamera-Setups vorliegen:

- **4-Kamera**: `cam_left_high`, `cam_right_high`, `cam_left_wrist`, `cam_right_wrist`
- **2-Kamera**: `cam_left_high`, `cam_right_high` (neuere Datensätze ohne Wrist-Cams)

Daher wurden zwei separate JSON-Mappings erstellt.

### Validation

```bash
cd /app/Groot-1.6
python3 -c "from examples.G1_DEX3.g1_dex3_config import g1_dex3_4cam_config; print('OK')"
# → Import OK, NEW_EMBODIMENT registered successfully.
```

---

## 5. Datensatz auf HuggingFace suchen

### Ergebnis der Recherche

Die Organisation **`unitreerobotics`** auf HuggingFace veröffentlicht offiziell
**13 G1+DEX3 Datensätze** (alle Apache 2.0, LeRobot-Format, AVP-Teleoperation):

#### 4-Kamera-Datensätze

| Dataset | Task | Episoden |
|---|---|:---:|
| `unitreerobotics/G1_Dex3_BlockStacking_Dataset` | Blöcke stapeln | 301 |
| `unitreerobotics/G1_Dex3_CameraPackaging_Dataset` | Kamerageräte verpacken | 201 |
| `unitreerobotics/G1_Dex3_GraspSquare_Dataset` | Quadrat greifen | 301 |
| `unitreerobotics/G1_Dex3_ObjectPlacement_Dataset` | Präzises Platzieren | 210 |
| `unitreerobotics/G1_Dex3_ToastedBread_Dataset` | Toast handhaben | 418 |

#### 2-Kamera-Datensätze

| Dataset | Task | Episoden |
|---|---|:---:|
| `unitreerobotics/G1_Dex3_PickApple_Dataset` | Apfel aufheben | 201 |
| `unitreerobotics/G1_Dex3_PickBottle_Dataset` | Flasche aufheben | 202 |
| `unitreerobotics/G1_Dex3_PickCharger_Dataset` | Ladegerät greifen | 148 |
| `unitreerobotics/G1_Dex3_PickDoll_Dataset` | Weiche Puppe aufheben | 286 |
| `unitreerobotics/G1_Dex3_PickGum_Dataset` | Kleines Objekt aufheben | 187 |
| `unitreerobotics/G1_Dex3_PickSnack_Dataset` | Snack aufheben | 239 |
| `unitreerobotics/G1_Dex3_PickTissue_Dataset` | Taschentuchbox aufheben | 202 |
| `unitreerobotics/G1_Dex3_Pouring_Dataset` | Flüssigkeit gießen | 326 |

---

## 6. Datensatz vorbereiten

### Gewählter Datensatz: `G1_Dex3_BlockStacking_Dataset`

Ausgewählt wegen: 4-Kamera-Setup (repräsentativ), 301 Episoden (gute Datenmenge),
bimanipulative Task (anspruchsvoller als einfaches Pick-and-Place).

### Schritt 1: Format prüfen

Nach dem Download der Metadaten zeigte sich ein kritisches Problem:

```json
{ "codebase_version": "v3.0" }
```

**GR00T N1.6 erwartet LeRobot v2.1 — der Datensatz ist im neueren v3.0 Format.**

Die wesentlichen Unterschiede zwischen den Formaten:

| | LeRobot v2.1 | LeRobot v3.0 |
|---|---|---|
| Datenpfad | `data/chunk-000/episode_000001.parquet` | `data/chunk-000/file-000.parquet` |
| Videopfad | `videos/chunk-000/{key}/episode_000001.mp4` | `videos/{key}/chunk-000/file-000.mp4` |
| Episoden-Metadaten | `meta/episodes.jsonl` | `meta/episodes/chunk-000/file-000.parquet` |
| Tasks | `meta/tasks.jsonl` | `meta/tasks.parquet` |
| Video-Speicherung | eine MP4 pro Episode | alle Episoden eines Chunks in einer MP4 |

### Schritt 2: Download (8,6 GB)

```bash
huggingface-cli download unitreerobotics/G1_Dex3_BlockStacking_Dataset \
    --repo-type dataset \
    --local-dir /data/unitreerobotics/G1_Dex3_BlockStacking_Dataset
```

Download-Inhalt: 301 Episoden × 4 Kameras × ~30s × 30fps (AV1-kodiert).

### Schritt 3: Konvertierung v3.0 → v2.1

*(Abweichung vom ursprünglichen Plan — siehe [Abschnitt 7](#7-abweichungen-vom-ursprünglichen-plan))*

```bash
/usr/bin/python3 scripts/lerobot_conversion/convert_v3_to_v2_standalone.py \
    --repo-id unitreerobotics/G1_Dex3_BlockStacking_Dataset \
    --root /data
```

Was die Konvertierung tut:

1. **`meta/info.json`**: `codebase_version` auf `v2.1` setzen, Dateipfad-Templates aktualisieren
2. **`meta/tasks.jsonl`**: aus `tasks.parquet` generieren
3. **`data/`**: konsolidierte Parquet-Dateien in per-Episode-Dateien aufteilen
4. **`videos/`**: mit `ffmpeg` die verketteten MP4-Dateien anhand von Timestamps in
   per-Episode-Dateien schneiden (1.204 MP4-Dateien total)
5. **`meta/episodes.jsonl` + `episodes_stats.jsonl`**: aus Episoden-Parquet rekonstruieren
6. v3.0 Original sichern als `G1_Dex3_BlockStacking_Dataset_v30`

### Schritt 4: GR00T-Erweiterung (`meta/modality.json`)

GR00T erfordert eine `meta/modality.json` Datei, die nicht Teil des Standard-LeRobot-Formats ist.
Diese beschreibt, wie der 28-Dim State/Action-Vektor in semantische Gruppen aufgeteilt wird und
welche HuggingFace-Spalten die Videodaten enthalten.

```bash
cp examples/G1_DEX3/modality_4cam.json \
   /data/unitreerobotics/G1_Dex3_BlockStacking_Dataset/meta/modality.json
```

### Schritt 5: Validierung

```python
from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
ds = ShardedSingleStepDataset(
    dataset_path='/data/unitreerobotics/G1_Dex3_BlockStacking_Dataset',
    embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
    modality_configs=g1_dex3_4cam_config,
    video_backend='torchvision_av',
)
# → Generated 271 shards, 276.681 trainable steps ✓
```

### Ergebnis: Fertiger Datensatz

```
/data/unitreerobotics/G1_Dex3_BlockStacking_Dataset/
├── meta/
│   ├── info.json              (v2.1, robot_type: Unitree_G1)
│   ├── modality.json          (GR00T-Erweiterung: State/Action/Video-Mapping)
│   ├── tasks.jsonl            (task_index 0: "stack three block")
│   ├── episodes.jsonl         (301 Episoden)
│   ├── episodes_stats.jsonl
│   └── stats.json
├── data/chunk-000/
│   ├── episode_000000.parquet
│   ├── ...
│   └── episode_000300.parquet  (301 Dateien, 28-Dim state + action)
└── videos/chunk-000/
    ├── observation.images.cam_left_high/   (301 mp4)
    ├── observation.images.cam_right_high/  (301 mp4)
    ├── observation.images.cam_left_wrist/  (301 mp4)
    └── observation.images.cam_right_wrist/ (301 mp4)
```

---

## 7. Abweichungen vom ursprünglichen Plan

### Abweichung 1: Konvertierungsskript neu geschrieben

**Ursprünglicher Plan:**
Das vorhandene Konvertierungsskript `scripts/lerobot_conversion/convert_v3_to_v2.py` verwenden,
wie in der README beschrieben.

**Problem:**
Das Skript importiert die `lerobot`-Bibliothek aus `/app/lerobot/src/`. Beim Versuch, diese zu
nutzen, traten mehrere Inkompatibilitäten auf:

1. **`draccus` nicht gefunden** — das Paket ist in `/usr/local/lib/python3.10/dist-packages/`
   installiert, aber nicht im aktiven Python-Interpreter (`/app/Isaac-GR00T/.venv/bin/python3`).

2. **Python-Versionskonflikt** — der `/app/lerobot` Code verwendet Python 3.12 Syntax
   (PEP 695 Type Parameter: `def foo[T: JsonLike](...):`), die unter Python 3.10 einen
   `SyntaxError` wirft:
   ```
   SyntaxError: invalid syntax
   ```
   GR00T N1.6 und der Container laufen jedoch auf Python 3.10.

3. **Dediziertes venv laut README** — die `pyproject.toml` des Konvertierungsskripts verlangt
   eine spezifische lerobot-Version per Git-Commit:
   ```
   lerobot @ git+https://github.com/huggingface/lerobot.git@c75455a6de5c818fa1bb69fb2d92423e86c70475
   ```
   Diese Installation hätte einen vollständigen `git clone` des lerobot-Repositorys ausgelöst
   (mehrere GB, langsam, netzwerkabhängig).

**Gewählte Lösung:**
Ein eigenständiges Skript `convert_v3_to_v2_standalone.py` schreiben, das:
- **keine externe `lerobot`-Abhängigkeit** hat
- alle benötigten Hilfsfunktionen (`load_info`, `unflatten_dict`, etc.) inline implementiert
- nur Standardbibliotheken plus `pyarrow`, `pandas`, `jsonlines`, `tqdm` verwendet
  (alle bereits im Container verfügbar oder einfach installierbar)
- denselben Konvertierungslogik-Kern wie das Original verwendet

**Vorteil dieser Lösung:**
Das Skript ist wiederverwendbar für alle 13 `unitreerobotics`-Datensätze, ohne jedes Mal
eine lerobot-Version installieren zu müssen.

---

### Abweichung 2: Zwei Modality-Configs statt einer

**Ursprünglicher Plan:**
Eine einzelne Modality-Config für G1+DEX3 erstellen.

**Problem erkannt:**
Bei der HuggingFace-Recherche zeigte sich, dass die 13 Datensätze in zwei unterschiedliche
Kamera-Setups aufgeteilt sind (4-Kamera vs. 2-Kamera).

**Gewählte Lösung:**
Zwei Configs und zwei JSON-Mappings:
- `g1_dex3_4cam_config` + `modality_4cam.json` für die älteren, vollständigeren Datensätze
- `g1_dex3_2cam_config` + `modality_2cam.json` für die neueren, leichteren Datensätze

Die 4-Kamera-Variante wird als `NEW_EMBODIMENT` registriert (Standard), die 2-Kamera-Variante
ist im gleichen File definiert und kann bei Bedarf stattdessen registriert werden.

---

### Abweichung 3: `task_index`-Spalte statt `annotation.human.task_description`

**Ursprünglicher Plan:**
Die Modality-Config sollte die Annotation über `annotation.human.task_description` ansprechen
(wie im `cube_to_bowl_5` Demo-Datensatz).

**Problem erkannt:**
Die `unitreerobotics`-Datensätze enthalten **keine** Spalte `annotation.human.task_description`.
Sie verwenden nur `task_index` (Ganzzahl-Index in `tasks.jsonl`).

**Gewählte Lösung:**
In der `modality.json` das `original_key`-Mapping nutzen, das GR00T genau für diesen Fall
vorsieht:
```json
"annotation": {
    "human.task_description": {
        "original_key": "task_index"
    }
}
```
GR00T liest intern über `original_key` den Wert aus der Parquet-Spalte `task_index` und
mappt ihn auf die semantische Bezeichnung `human.task_description`. Es war **keine Änderung
an den Parquet-Dateien** nötig.

---

## 8. Dateiübersicht

### Neu erstellt in `/app/Groot-1.6/`

| Datei | Beschreibung |
|---|---|
| `examples/G1_DEX3/g1_dex3_config.py` | GR00T Modality-Config (4-cam + 2-cam) für G1+DEX3 |
| `examples/G1_DEX3/modality_4cam.json` | JSON-Schlüssel-Mapping für 4-Kamera-Datensätze |
| `examples/G1_DEX3/modality_2cam.json` | JSON-Schlüssel-Mapping für 2-Kamera-Datensätze |
| `examples/G1_DEX3/README.md` | Kurzanleitung mit Joint-Tabelle und Fine-tuning-Befehlen |
| `examples/G1_DEX3/SETUP_DOCUMENTATION.md` | Diese Datei |
| `scripts/lerobot_conversion/convert_v3_to_v2_standalone.py` | Eigenständiger v3→v2 Konverter |

### Vorhandener Container-Inhalt (unverändert)

| Pfad | Inhalt |
|---|---|
| `/app/Isaac-GR00T/` | GR00T N1.7 (vorinstalliert) |
| `/app/lerobot/` | HuggingFace LeRobot |
| `/app/unitree_sdk2_python/` | Unitree SDK2 Python |

### Neu geklont

| Pfad | Inhalt |
|---|---|
| `/app/Groot-1.6/` | GR00T N1.6 (`n1.6-release` Branch) |

### Heruntergeladen und aufbereitet

| Pfad | Inhalt |
|---|---|
| `/data/unitreerobotics/G1_Dex3_BlockStacking_Dataset/` | Konvertierter Datensatz (v2.1, 8,6 GB) |
| `/data/unitreerobotics/G1_Dex3_BlockStacking_Dataset_v30/` | v3.0 Original-Backup |

---

## 9. Fine-tuning starten

### Voraussetzung: Modellgewichte herunterladen

```bash
huggingface-cli download nvidia/GR00T-N1.6-3B --local-dir /data/models/GR00T-N1.6-3B
```

### Fine-tuning starten

```bash
cd /app/Groot-1.6
export NUM_GPUS=1
CUDA_VISIBLE_DEVICES=0 uv run python gr00t/experiment/launch_finetune.py \
    --base-model-path /data/models/GR00T-N1.6-3B \
    --data-config examples/G1_DEX3/modality_4cam.json \
    --dataset-path /data/unitreerobotics/G1_Dex3_BlockStacking_Dataset \
    --embodiment-tag new_embodiment \
    --output-dir /data/g1_dex3_blockstacking_finetune \
    --num-gpus ${NUM_GPUS} \
    --embodiment-config-module examples.G1_DEX3.g1_dex3_config
```

### Inferenz-Server nach dem Training

```bash
cd /app/Groot-1.6
uv run python gr00t/eval/run_gr00t_server.py \
    --model-path /data/g1_dex3_blockstacking_finetune/checkpoint-XXXXX \
    --embodiment-tag new_embodiment \
    --embodiment-config-module examples.G1_DEX3.g1_dex3_config
```

### Weitere Datensätze konvertieren

Das Standalone-Skript funktioniert für alle `unitreerobotics`-Datensätze:

```bash
# Datensatz herunterladen
huggingface-cli download unitreerobotics/G1_Dex3_ToastedBread_Dataset \
    --repo-type dataset \
    --local-dir /data/unitreerobotics/G1_Dex3_ToastedBread_Dataset

# Konvertieren
/usr/bin/python3 scripts/lerobot_conversion/convert_v3_to_v2_standalone.py \
    --repo-id unitreerobotics/G1_Dex3_ToastedBread_Dataset \
    --root /data

# modality.json hinzufügen (4-cam)
cp examples/G1_DEX3/modality_4cam.json \
   /data/unitreerobotics/G1_Dex3_ToastedBread_Dataset/meta/modality.json

# oder für 2-cam Datensätze (PickApple, PickBottle, etc.)
cp examples/G1_DEX3/modality_2cam.json \
   /data/unitreerobotics/G1_Dex3_PickApple_Dataset/meta/modality.json
```
