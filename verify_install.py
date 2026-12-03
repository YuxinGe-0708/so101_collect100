"""Check actual Windows dependency imports and H.264 support; no device access."""
from pathlib import Path
import sys
import tempfile

# Applies the same Conda DLL/Tcl setup as the collection entry point.
import collect_so101
import av
import cv2
import datasets
import numpy as np
import torch
import tkinter
from PIL import ImageTk
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.robots.so101_follower import SO101Follower
from lerobot.teleoperators.so101_leader import SO101Leader

with tempfile.TemporaryDirectory(prefix='so101_codec_') as folder:
    video=Path(folder)/'h264_check.mp4'
    with av.open(str(video),'w') as container:
        stream=container.add_stream('h264',rate=30)
        stream.width=64;stream.height=48;stream.pix_fmt='yuv420p'
        for i in range(3):
            frame=av.VideoFrame.from_ndarray(np.full((48,64,3),i*40,np.uint8),format='rgb24')
            for packet in stream.encode(frame):container.mux(packet)
        for packet in stream.encode():container.mux(packet)
    with av.open(str(video)) as container:
        assert sum(1 for _ in container.decode(video=0))==3
print('Dependency imports and H.264 encode/decode passed.')
print('Python',sys.version.split()[0],'PyAV',av.__version__,'Torch',torch.__version__,
      'NumPy',np.__version__,'datasets',datasets.__version__)
print('No physical devices were opened.')
