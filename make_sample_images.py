"""
make_sample_images.py  ->  run once:  python make_sample_images.py
Creates a fake "port" before/after pair in sample_images/ for testing.
Later, put your real Google Earth / NASA pairs in the same folder, named
    portname_before.jpg   and   portname_after.jpg
"""
import os
import numpy as np
from PIL import Image, ImageDraw

os.makedirs("sample_images", exist_ok=True)

rng = np.random.default_rng(1)
sea = np.zeros((500, 800, 3), dtype=np.uint8)
sea[:] = (30, 70, 120)
noise = rng.integers(-6, 7, size=sea.shape)
sea = np.clip(sea.astype(int) + noise, 0, 255).astype(np.uint8)

before = Image.fromarray(sea.copy())
d = ImageDraw.Draw(before)
d.rectangle([0, 400, 800, 500], fill=(150, 140, 120))      # land / dock
for x in (100, 250, 400):                                  # 3 ships
    d.rectangle([x, 300, x + 80, 330], fill=(220, 220, 220))

after = Image.fromarray(sea.copy())
d = ImageDraw.Draw(after)
d.rectangle([0, 400, 800, 500], fill=(150, 140, 120))
d.rectangle([100, 300, 180, 330], fill=(220, 220, 220))    # same ship
for x in (330, 480, 620):                                  # new ships
    d.rectangle([x, 200, x + 90, 235], fill=(240, 240, 240))
d.rectangle([600, 420, 760, 470], fill=(90, 90, 90))       # new building

before.save("sample_images/port_before.png")
after.save("sample_images/port_after.png")
print("Created sample_images/port_before.png and port_after.png")