import os
import numpy as np

# Project root directory (one level above src/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

IMG_EXT = (".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif")
AUDIO_EXT = (".mp3", ".wav", ".ogg", ".m4a", ".flac")

# ----------------------------------------------------------------------------
# Timeline (seconds)
# ----------------------------------------------------------------------------
T_LAUNCH = 3.2          # drones rise from the ground into the swarm
T_VORTEX_END = 6.6      # swirling swarm
T_SPHERE_START = 6.6    # swarm -> sphere
T_SPHERE_FORMED = 9.6
T_SPHERE_END = 13.6     # sphere rotates
T_FACE_START = 13.6     # sphere -> portrait
T_FACE_FORMED = 18.2
FIREWORK_START = 7.0

# >>> WINDOW SHAPE: change this to make the window wider/narrower (width / height) <<<
#     9/16 = tall phone-style   1.0 = square   4/3 = wide   16/9 = very wide (landscape)
WINDOW_ASPECT = 16 / 9
CAM_D = 2.3             # camera distance (perspective strength)

WARM = np.array([1.0, 0.80, 0.70], np.float32)
