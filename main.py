"""make.fun Growth entry (Astral Age): copies keyframes.jpg to /output/entry.png.

Standard library only. The video itself (video.mp4) and the stills sheet
(keyframes.jpg) are committed in this repository; generate_video.py is the
program that made the video on the builder's own machine.
"""
import os
import shutil

out = os.path.join(os.environ.get('MAKEFUN_OUTPUT_DIR', '/output'), 'entry.png')
shutil.copyfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'keyframes.jpg'), out)
print(out)
