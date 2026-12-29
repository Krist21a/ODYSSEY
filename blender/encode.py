"""Mux Blender's original 25 fps film frames without retiming."""
from pathlib import Path
import os
import subprocess
import imageio_ffmpeg as ff

root = Path(__file__).resolve().parents[1]
os.chdir(root)
folder = Path('work/dailies')
for frame in range(1, 251):
    with (folder / f'ody_{frame:04}.png').open('rb') as f:
        f.seek(-8, os.SEEK_END)
        assert f.read(4) == b'IEND', frame
dest = 'media/ODY01.mp4'
subprocess.run([ff.get_ffmpeg_exe(), '-loglevel', 'error', '-framerate', '25',
                '-start_number', '1', '-i', 'work/dailies/ody_%04d.png', '-frames:v', '250',
                '-c:v', 'libx264', '-threads', '4', '-preset', 'fast', '-crf', '16', '-g', '25',
                '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-an', '-y', dest], check=True)
duration = ff.count_frames_and_secs(dest)
assert duration == (250, 10.), duration
print('Final film', duration, Path(dest).stat().st_size, 'bytes')
