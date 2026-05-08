from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)

# Unitree G1 with DEX3 dexterous hands (3-finger, 7 DOF per hand)
#
# State / Action layout (28 dimensions total):
#   [0:7]   left_arm  — kLeftShoulderPitch/Roll/Yaw, kLeftElbow,
#                        kLeftWristRoll/Pitch/Yaw
#   [7:14]  right_arm — kRightShoulderPitch/Roll/Yaw, kRightElbow,
#                        kRightWristRoll/Pitch/Yaw
#   [14:21] left_dex3 — kLeftHandThumb0/1/2,
#                        kLeftHandMiddle0/1, kLeftHandIndex0/1
#   [21:28] right_dex3— kRightHandThumb0/1/2,
#                        kRightHandIndex0/1, kRightHandMiddle0/1
#
# Matches the joint ordering used by unitreerobotics/G1_Dex3_* datasets.

# --- 4-camera config (cam_left_high + cam_right_high + both wrist cams) ---
# Use with: G1_Dex3_BlockStacking, G1_Dex3_CameraPackaging,
#           G1_Dex3_GraspSquare, G1_Dex3_ObjectPlacement, G1_Dex3_ToastedBread

g1_dex3_4cam_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "cam_left_high",
            "cam_right_high",
            "cam_left_wrist",
            "cam_right_wrist",
        ],
    ),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "left_arm",
            "right_arm",
            "left_dex3",
            "right_dex3",
        ],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(16)),
        modality_keys=[
            "left_arm",
            "right_arm",
            "left_dex3",
            "right_dex3",
        ],
        action_configs=[
            # left_arm — relative joint position deltas
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            # right_arm — relative joint position deltas
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            # left_dex3 — absolute position commands (direct joint angle targets)
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            # right_dex3 — absolute position commands (direct joint angle targets)
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.task_description"],
    ),
}

# --- 2-camera config (cam_left_high + cam_right_high only) ---
# Use with: G1_Dex3_PickApple, G1_Dex3_PickBottle, G1_Dex3_PickCharger,
#           G1_Dex3_PickDoll, G1_Dex3_PickGum, G1_Dex3_PickSnack,
#           G1_Dex3_PickTissue, G1_Dex3_Pouring

g1_dex3_2cam_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "cam_left_high",
            "cam_right_high",
        ],
    ),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "left_arm",
            "right_arm",
            "left_dex3",
            "right_dex3",
        ],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(16)),
        modality_keys=[
            "left_arm",
            "right_arm",
            "left_dex3",
            "right_dex3",
        ],
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.task_description"],
    ),
}

# Register the 4-camera variant as the default NEW_EMBODIMENT.
# Switch to g1_dex3_2cam_config if your dataset has no wrist cameras.
register_modality_config(g1_dex3_4cam_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
