"""Headed check that every 3D ROI is drawn in its own colour.

Builds a 3-plane stack with N square ROIs, each given a distinct colour,
opens the 3D view top-down with the image channel off and the labels at
full opacity, renders the canvas on the real GPU, and checks the pixel at
each ROI's centre is that ROI's colour (so two ROIs swapping colours
fails too). Before ``view_3d._labels_colormap`` (vispy's 1024-texel
resampled colormap), 161 of 195 and 255 of 1000 came out right (measured
with this script's earlier colour-count check).

Run on a real display (exits 1, with a message, if the 3D view does not
open or any ROI is drawn in another colour):
    DISPLAY=:1 LD_LIBRARY_PATH="" QT_QPA_PLATFORM=xcb \
        /usr/bin/python3 tests/headed_3d_label_colours.py [N_ROIS] [OUT_DIR]

N_ROIS defaults to 195 (the GQR183 file's count); try 1000 too. The render
is saved as OUT_DIR/label_blocks.png (default: a new temporary folder).
The app's settings go to a throwaway file, so your own Montaris settings
are not read or touched.

Also run by .github/workflows/release.yml (job smoke-3d) on GitHub's
Windows/macOS/Linux runners, which have no GPU (software OpenGL); that job
passes N_ROIS and OUT_DIR (smoke/<N_ROIS>) and uploads that folder, so keep
the two arguments in step with it.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402


def _distinct_colours(n, rng):
    """n RGB colours from a grid, each pair at least a grid step apart in
    some channel (25 up to 200 ROIs, else 10)."""
    step = 25 if n <= 200 else 10
    levels = np.arange(30, 256, step)
    capacity = levels.size ** 3
    if not 1 <= n <= capacity:
        raise SystemExit(f"N_ROIS must be between 1 and {capacity}")
    picks = rng.choice(capacity, size=n, replace=False)
    rgb = levels[np.column_stack(np.unravel_index(picks, (levels.size,) * 3))]
    return [tuple(int(v) for v in c) for c in rgb]


def main():
    n_rois = int(sys.argv[1]) if len(sys.argv) > 1 else 195
    colours = dict(zip(range(1, n_rois + 1),
                       _distinct_colours(n_rois, np.random.default_rng(0))))
    out_dir = sys.argv[2] if len(sys.argv) > 2 else tempfile.mkdtemp(prefix="montaris-colours-")
    from PIL import Image
    from PySide6.QtWidgets import QApplication
    qa = QApplication.instance() or QApplication(sys.argv)
    import montaris.app as montaris_app
    from montaris.app import MontarisApp
    from montaris.layers import ImageLayer, MontageDocument, VolumeROILayer
    from PySide6.QtCore import QSettings

    settings_file = os.path.join(tempfile.mkdtemp(prefix="montaris-headed-"), "settings.ini")

    class _ScratchSettings(QSettings):
        def __init__(self, *_args, **_kwargs):
            super().__init__(settings_file, QSettings.IniFormat)

    montaris_app.QSettings = _ScratchSettings          # this process only
    from vispy.util.quaternion import Quaternion

    grid = int(np.ceil(np.sqrt(n_rois)))
    block = 12 if n_rois <= 200 else 8
    vol = np.zeros((3, grid * block, grid * block), np.uint8)
    labels = np.zeros(vol.shape, np.uint16)
    for lid in colours:
        gy, gx = divmod(lid - 1, grid)
        labels[:, gy * block + 2:(gy + 1) * block - 2, gx * block + 2:(gx + 1) * block - 2] = lid

    app = MontarisApp()
    app.resize(1200, 1000)
    app.show()
    image = ImageLayer("img", vol.max(axis=0))
    app.layer_stack.set_image(image)
    doc = MontageDocument(name="blocks", image_layer=image, volume_data=vol, volume_axes="ZYX")
    doc.labels_3d = labels
    doc.labels_meta = {lid: {"name": f"R{lid}", "color": c, "opacity": 255,
                             "visible": True, "fill_mode": "solid"}
                       for lid, c in colours.items()}
    app._documents = [doc]
    app._active_doc_index = 0
    for lid in colours:
        app.layer_stack.roi_layers.append(VolumeROILayer(doc, lid))
    app.layer_panel.refresh()

    def pump(seconds):
        end = time.time() + seconds
        while time.time() < end:
            qa.processEvents()
            time.sleep(0.01)

    app._open_view_3d()
    panel = app._view3d_panel
    if panel is None:
        raise SystemExit("the 3D view did not open")
    deadline = time.time() + 60
    while not (panel._volumes and panel._labels_volume is not None) and time.time() < deadline:
        pump(0.05)
    if panel._channel_toggles:
        panel._channel_toggles[0].setChecked(False)     # labels only
    panel._labels_opacity_slider.setValue(100)
    pump(0.4)
    cam = panel._view.camera
    cam._quaternion = Quaternion.create_from_axis_angle(math.radians(90), 1, 0, 0)
    cam.set_range()
    cam.view_changed()
    pump(0.8)

    rgb = panel._canvas.render()[..., :3].astype(int)
    try:
        from vispy.gloo import gl
        panel._canvas.set_current()
        print(f"OpenGL: {gl.glGetParameter(gl.GL_RENDERER)} | {gl.glGetParameter(gl.GL_VERSION)}")
    except Exception as exc:  # noqa: BLE001 -- informational only
        print(f"OpenGL: unknown ({exc})")
    path = os.path.join(out_dir, "label_blocks.png")
    Image.fromarray(rgb.astype(np.uint8)).save(path)
    # The pixel at each ROI's centre, through the scene-to-canvas transform
    # (canvas pixels may be device pixels: scale by the render's size).
    to_canvas = panel._view.scene.node_transform(panel._canvas.scene)
    scale = np.array([rgb.shape[1], rgb.shape[0]]) / np.asarray(panel._canvas.size)
    centre = (block - 1) / 2
    wrong = []
    for lid, colour in colours.items():
        gy, gx = divmod(lid - 1, grid)
        p = to_canvas.map(np.array([gx * block + centre, gy * block + centre, 1.0, 1.0]))
        x, y = np.floor(p[:2] / p[3] * scale).astype(int)
        inside = 0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0]
        if not inside or np.abs(rgb[y, x] - np.asarray(colour)).max() > 3:
            wrong.append(lid)
    print(f"texture {type(panel._labels_volume._texture).__name__}; render saved to {path}")
    print(f"ROIs drawn in their own colour: {n_rois - len(wrong)} of {n_rois}"
          + (f"; wrong: {wrong[:20]}{'...' if len(wrong) > 20 else ''}" if wrong else ""),
          flush=True)
    # os._exit: skip app.close() and its teardown on a headed GL context.
    os._exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
