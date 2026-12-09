"""OVITO render of a stepped fcc(111) surface for Fig. 1a: the physical picture behind the lattice model of Fig. 1b.

    LD_LIBRARY_PATH=~/.venvs/structviz/syslib/root/usr/lib/x86_64-linux-gnu \
        ~/.venvs/structviz/bin/python manuscript/render_surface.py [--draft]

Writes manuscript/figures/fig01a_surface.png (the ray-traced image) and fig01a_surface.json (the image positions of
the labelled features), which paper_figures.fig01 places above the model sketch. Needs OVITO 3.17 (structviz venv).

Geometry: Cu, nearest-neighbour distance d = 2.556 A, close-packed (111) terraces stacked ABC, steps along the
close-packed row [1-10] (x), descending towards the viewer (-y). Three steps, from the back:
  - a straight step (achiral);
  - a step with a misoriented segment: a staircase of kinks that all shift the edge the same way (one handedness);
  - a thermally roughened step: kinks shifting the edge forward or back at random (both handednesses).
x -> -x is a mirror plane of the (111) terrace that maps a forward kink onto a backward one, so the two kink types
are enantiomorphs. The kink atom (outer corner of the upper terrace) is coloured by handedness.
"""
import json
import os
import sys
import tempfile

import numpy as np
from matplotlib.colors import to_rgb
from PIL import Image

from ovito.data import DataCollection
from ovito.pipeline import Pipeline, StaticSource
from ovito.vis import TachyonRenderer, Viewport

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
DRAFT = "--draft" in sys.argv

D = 2.556                      # Cu nearest-neighbour distance (A)
ROW = D * np.sqrt(3) / 2       # spacing of close-packed rows within a layer
DZ = D * np.sqrt(2 / 3)        # (111) interlayer spacing
NX = 44                        # atoms along the step
W = 6                          # terrace width in rows
TERR = ["#7a4120", "#a5612f", "#cc8a52", "#f0c08f", "#f7dcc0"]   # copper shades, lower -> higher terrace
KINK = {+1: "#6a4ce2", -1: "#e0a21b"}    # kink handedness: forward / backward step of the edge along +x
RAD = 1.26

# edge position (in rows, relative to the terrace's nominal edge) of each step, per column x = 0..NX-1
straight = np.zeros(NX, int)
stair = np.zeros(NX, int)
for i, c in enumerate(range(14, 29, 3)):          # five same-sign kinks, one every three atoms
    stair[c:] = -(i + 1)
rough = np.zeros(NX, int)
for c, s in ((4, -1), (8, +1), (13, -1), (17, +1), (22, +1), (26, -1), (31, -1), (35, +1), (39, +1), (42, -1)):
    rough[c:] += s
STEPS = [rough - 2, stair, straight]              # front (lower) to back (higher); the rough step sits 2 rows forward
NL = len(STEPS) + 1                               # terraces 0..3, plus one buried layer below terrace 0


def edge_row(k, x):
    """First row (front-most) present in terrace layer k >= 1 at column x."""
    return k * W + STEPS[k - 1][x]


pos, col, kind = [], [], []
nrows = (NL + 1) * W
for k in range(-1, NL):                           # k = -1: buried layer under terrace 0
    shift = (k + 1) * np.array([D / 2, D * np.sqrt(3) / 6])  # ABC stacking offset
    for j in range(-1, nrows):
        for x in range(-1, NX + 1):
            xx = x + 0.5 * (j % 2)                # close-packed rows offset by half a spacing
            if k >= 1:
                xc = min(max(int(round(xx - 0.25)), 0), NX - 1)
                if j < edge_row(k, xc):
                    continue
            p = np.array([xx * D, j * ROW, k * DZ]) + np.r_[shift, 0]
            pos.append(p)
            col.append(TERR[min(max(k, 0), len(TERR) - 1)] if k >= 0 else TERR[0])
            kind.append(0)
pos = np.array(pos)
col = [to_rgb(c) for c in col]

# kink atoms: at each column where a step edge jumps, the front-most atom of the protruding side
labels = {}
for k in range(1, NL):
    e = STEPS[k - 1]
    for x in range(NX - 1):
        if e[x + 1] == e[x]:
            continue
        s = +1 if e[x + 1] < e[x] else -1         # edge moves forward (towards the viewer) along +x, or back
        xk = x + 1 if s > 0 else x                # the protruding column
        j = edge_row(k, xk)
        xx = xk + 0.5 * (j % 2)
        target = np.array([xx * D, j * ROW, k * DZ]) + np.r_[(k + 1) * np.array([D / 2, D * np.sqrt(3) / 6]), 0]
        i = int(np.argmin(np.linalg.norm(pos - target, axis=1)))
        col[i] = to_rgb(KINK[s])
        kind[i] = s

# crop to the window: x in [0, NX), rows of terrace 0..3 (no buried layer edges visible)
x_lo, x_hi = 0.0, (NX - 0.5) * D
y_lo, y_hi = 1 * ROW, (NL - 1) * W * ROW + 5 * ROW
keep = (pos[:, 0] >= x_lo) & (pos[:, 0] <= x_hi) & (pos[:, 1] >= y_lo) & (pos[:, 1] <= y_hi)
pos, col, kind = pos[keep], [c for c, m in zip(col, keep) if m], np.array(kind)[keep]

data = DataCollection()
data.create_cell(np.diag([200.0, 200.0, 200.0]), pbc=(False, False, False)).vis.enabled = False
part = data.create_particles(count=len(pos))
part.create_property("Position", data=pos)
part.create_property("Color", data=np.array(col))
part.create_property("Radius", data=np.full(len(pos), RAD))
pipe = Pipeline(source=StaticSource(data=data))
pipe.add_to_scene()

tilt = np.deg2rad(52)                             # camera elevation from the surface normal
direction = np.array([0.0, np.sin(tilt), -np.cos(tilt)])
center = np.array([(x_lo + x_hi) / 2, (y_lo + y_hi) / 2, 2.0 * DZ])
half_h = 0.5 * ((y_hi - y_lo) * np.cos(tilt) + 3 * DZ * np.sin(tilt)) + 2.0
vp = Viewport(type=Viewport.Type.Ortho, camera_dir=tuple(direction), camera_pos=tuple(center - 200 * direction),
              fov=half_h)
vp.camera_up = (0.0, np.cos(tilt), np.sin(tilt))
aspect = (x_hi - x_lo + 2 * RAD) / (2 * half_h)
H = 520 if DRAFT else 900
size = (int(H * aspect), H)
ren = (TachyonRenderer(ambient_occlusion=False, antialiasing_samples=4, shadows=False) if DRAFT else
       TachyonRenderer(ambient_occlusion=True, ambient_occlusion_brightness=0.8, ambient_occlusion_samples=16,
                       antialiasing_samples=9, shadows=False, direct_light_intensity=0.85))
tmp = os.path.join(tempfile.mkdtemp(prefix="ovito_"), "r.png")
vp.render_image(size=size, filename=tmp, background=(1, 1, 1), renderer=ren)
pipe.remove_from_scene()
img = Image.open(tmp).convert("RGB")
img.save(os.path.join(OUT, "fig01a_surface.png"))


def to_px(p):
    """Image pixel (column, row) of a 3D point for the orthographic camera above."""
    right = np.array([1.0, 0.0, 0.0])
    up = np.array([0.0, np.cos(tilt), np.sin(tilt)])
    s = size[1] / (2 * half_h)
    v = np.asarray(p) - center
    return float(size[0] / 2 + s * v @ right), float(size[1] / 2 - s * v @ up)


# label anchors: right end of each step edge (at the top of the upper terrace) and the terrace width
anchors = {}
for name, k in (("rough", 1), ("stair", 2), ("straight", 3)):
    j = edge_row(k, NX - 1)
    anchors[name] = to_px([x_hi, j * ROW, k * DZ])
anchors["stair_mid"] = to_px([15 * D, edge_row(2, 15) * ROW, 2 * DZ])
anchors["W_lo"] = to_px([x_lo, edge_row(1, 0) * ROW, 1 * DZ])
anchors["W_hi"] = to_px([x_lo, edge_row(2, 0) * ROW, 2 * DZ])
json.dump(dict(size=size, anchors=anchors, kink_colors=KINK, n_atoms=int(len(pos)),
               n_kinks={str(s): int(np.sum(kind == s)) for s in (1, -1)}),
          open(os.path.join(OUT, "fig01a_surface.json"), "w"), indent=1)
print(f"fig01a_surface.png {size}, {len(pos)} atoms, kinks {[int(np.sum(kind == s)) for s in (1, -1)]}")
