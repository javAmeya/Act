"""Fixed facts about the bimanual YAM and the ABC sim data."""

# 14D state and action: [left joint1..6, left gripper, right joint1..6, right gripper]
# joints are positions in radians, grippers are in [0, 1]
STATE_DIM = 14
GRIPPER_INDICES = [6, 13]

CAMERAS = ["top", "left", "right"]   # left / right are the wrist cameras
IMAGE_SIZE = 224                     # ABC stores 224x224 views
SIM_HEIGHT, SIM_WIDTH = 168, 224     # ABC eval renders 4:3, then pads to 224x224
FPS = 30