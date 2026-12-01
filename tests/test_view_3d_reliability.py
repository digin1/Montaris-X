"""3D viewer reliability: camera, Fill/Wand regions, labels overlay colours
and refresh, per-channel 3D ROI editing, and the ROI list's 3D voxel counts.

Measured on GQR183 (446 M voxels, 195 neuron ROIs): the view opened side-on;
Fill labelled every region of the whole volume on each click (19.7 s); a 3D
ROI on a second channel could be edited as the first channel's ROI of the
same number; 34 of 195 ROIs were drawn in a neighbour's colour (255 of 1000
right in a synthetic 1000-ROI render).
"""
from __future__ import annotations

import math
from unittest.mock import patch

import numpy as np
import pytest
from scipy.ndimage import label as cc_label

from montaris.layers import ImageLayer, MontageDocument

try:
    import vispy  # noqa: F401
    VISPY_AVAILABLE = True
except ImportError:
    VISPY_AVAILABLE = False


def _fill_reference(labels, seed):
    """Fill's component search before this change (the whole volume)."""
    old = labels[seed]
    comps, _ = cc_label(labels == old)
    mask = comps == comps[seed]
    if mask.sum() / mask.size >= 0.5:
        return None
    zs, ys, xs = np.where(mask)
    bbox = (zs.min(), zs.max() + 1, ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)
    z0, z1, y0, y1, x0, x1 = bbox
    return bbox, mask[z0:z1, y0:y1, x0:x1]


def _random_labels(rng, shape):
    labels = np.zeros(shape, dtype=np.uint16)
    for lid in range(1, int(rng.integers(1, 5)) + 1):
        z0, y0, x0 = (int(rng.integers(0, s)) for s in shape)
        dz, dy, dx = (int(rng.integers(1, s + 1)) for s in shape)
        labels[z0:z0 + dz, y0:y0 + dy, x0:x0 + dx] = lid
    if rng.random() < 0.4:                       # a hollow box: an enclosed hole
        z0, y0, x0 = (int(rng.integers(0, max(1, s - 4))) for s in shape)
        labels[z0:z0 + 4, y0:y0 + 4, x0:x0 + 4] = 9
        labels[z0 + 1:z0 + 3, y0 + 1:y0 + 3, x0 + 1:x0 + 3] = 0
    if rng.random() < 0.3:                       # spans two axes: two background slabs
        z = int(rng.integers(1, shape[0] - 1))
        labels[z] = 7
    return labels


def test_fill_component_matches_labelling_the_whole_volume():
    from montaris.widgets.view_3d import _fill_component
    rng = np.random.default_rng(3)
    cases = 0
    for trial in range(150):
        shape = tuple(int(v) for v in rng.integers(3, 14, 3))
        labels = _random_labels(rng, shape)
        seeds = [tuple(int(rng.integers(0, s)) for s in shape) for _ in range(6)]
        seeds.append(tuple(s - 1 for s in shape))           # a volume corner
        for seed in seeds:
            got = _fill_component(labels, int(labels[seed]), seed)
            want = _fill_reference(labels, seed)
            if want is None:
                assert got is None, (trial, seed)
            else:
                assert got is not None, (trial, seed)
                assert tuple(got[0]) == tuple(int(v) for v in want[0]), (trial, seed)
                np.testing.assert_array_equal(got[1], want[1])
            cases += 1
    assert cases > 1000


def test_fill_component_a_plane_cuts_off_a_thin_slab():
    """A label filling plane z=2 of 10 splits the background into a thin slab
    below (2 planes, < half: fills) and a thick one above (7 planes: refused).
    The complement of the labels' box is these two pieces, not one."""
    from montaris.widgets.view_3d import _fill_component
    labels = np.zeros((10, 6, 7), dtype=np.uint8)
    labels[2] = 5
    for seed in ((0, 3, 3), (1, 0, 6), (9, 5, 0), (5, 2, 2)):
        got = _fill_component(labels, 0, seed)
        want = _fill_reference(labels, seed)
        if want is None:
            assert got is None, seed
        else:
            assert got is not None, seed
            assert tuple(got[0]) == tuple(int(v) for v in want[0]), seed
            np.testing.assert_array_equal(got[1], want[1])
    assert _fill_component(labels, 0, (0, 3, 3)) is not None    # the thin slab fills
    assert _fill_component(labels, 0, (5, 3, 3)) is None        # the thick one is refused


def test_fill_component_on_all_background_refuses():
    from montaris.widgets.view_3d import _fill_component
    assert _fill_component(np.zeros((4, 5, 6), np.uint8), 0, (1, 1, 1)) is None


# ── The panel ──────────────────────────────────────────────────────────

def _doc(name, vol, ids=()):
    doc = MontageDocument(name=name, image_layer=ImageLayer(name, vol.max(axis=0)))
    doc.volume_data = vol
    doc.volume_axes = "ZYX"
    doc.ensure_labels_3d()
    for i in ids:
        lid = doc.reserve_label_id(name=f"{name} ROI")
        doc.labels_3d[1, 2 + i, 2:6] = lid
    return doc


def _panel(docs, vol):
    from montaris.widgets.view_3d import View3DPanel
    return View3DPanel(None, channels=[("c", vol, (1.0, 1.0, 1.0))], documents=docs)


def _screen(panel, x, y, z):
    """Canvas pixel of world point (x, y, z) = voxel (z, y, x), through the
    transform _ray_pick_seed inverts."""
    tr = panel._view.scene.node_transform(panel._view)
    p = tr.map(np.array([x, y, z, 1.0]))
    return np.asarray(p[:2], float) / (p[3] if p[3] else 1.0)


def _looks_down_z_like_2d(panel, shape):
    """Columns run left to right, rows top to bottom, and depth does not
    move a point on screen: the 2D image's layout, seen from above."""
    Z, Y, X = shape
    o = _screen(panel, 0, 0, 0)
    right = _screen(panel, X, 0, 0) - o
    down = _screen(panel, 0, Y, 0) - o
    deep = _screen(panel, 0, 0, Z) - o
    return (right[0] > 0 and abs(right[1]) < 1e-3 * right[0]
            and down[1] > 0 and abs(down[0]) < 1e-3 * down[1]
            and np.abs(deep).max() < 1e-3 * right[0]), (right, down, deep)


@pytest.mark.skipif(not VISPY_AVAILABLE, reason="vispy not installed")
def test_view_opens_top_down_and_reset_view_returns_there(qapp):
    from vispy.visuals._scalable_textures import GPUScaledTextured3D
    vol = (np.arange(4 * 10 * 12) % 200).astype(np.uint8).reshape((4, 10, 12))
    panel = _panel([_doc("ch", vol)], vol)
    try:
        panel.resize(400, 300)
        panel._rebuild_volumes()
        assert panel._volumes
        # uploaded as uint8 and scaled on the GPU (CPU scaling cost ~12 s on GQR183)
        assert all(isinstance(v._texture, GPUScaledTextured3D) for v in panel._volumes)
        ok, axes = _looks_down_z_like_2d(panel, vol.shape)
        assert ok, axes                                       # not side-on, not flipped
        panel._camera_rotate(30, 20)                          # the user turns it
        turned = panel.capture_state()["quaternion"]
        panel._rebuild_volumes()                              # e.g. the downsample slider
        assert panel.capture_state()["quaternion"] == turned  # keeps the user's angle
        assert not _looks_down_z_like_2d(panel, vol.shape)[0]
        panel._reset_view()
        assert _looks_down_z_like_2d(panel, vol.shape)[0]
    finally:
        panel.close()


@pytest.mark.skipif(not VISPY_AVAILABLE, reason="vispy not installed")
def test_reopening_3d_keeps_the_saved_angle(qapp):
    """If the saved camera is applied before the deferred first build has
    run, that build's top-down turn must not override it."""
    vol = (np.arange(4 * 10 * 12) % 200).astype(np.uint8).reshape((4, 10, 12))
    first = _panel([_doc("ch", vol)], vol)
    try:
        first._rebuild_volumes()
        first._camera_rotate(30, 20)
        saved = first.capture_state()
    finally:
        first.close()
    again = _panel([_doc("ch", vol)], vol)
    try:
        again.apply_state(saved)
        again._rebuild_volumes()
        assert again.capture_state()["quaternion"] == saved["quaternion"]
    finally:
        again.close()


class _Press:
    button = 1
    pos = (5, 5)


@pytest.mark.skipif(not VISPY_AVAILABLE, reason="vispy not installed")
@pytest.mark.parametrize("tool, seed", [
    ("paint", (1, 2, 2)),   # the brush would write id 1 around the seed
    ("fill", (1, 5, 2)),    # the first channel's ROI 2: Fill would relabel it to 1
    ("wand", (1, 7, 7)),    # a small bright blob on background: Wand would claim it
])
def test_editing_a_3d_roi_of_another_channel_is_refused(qapp, tool, seed):
    """Both channels have an ROI numbered 1; the view edits the first one's."""
    from PySide6.QtWidgets import QMessageBox
    vol = np.full((3, 10, 10), 100, np.uint8)
    vol[1, 7:9, 7:9] = 250
    first, second = _doc("ch0", vol, ids=(0, 3)), _doc("ch1", vol, ids=(0,))
    panel = _panel([first, second], vol)
    try:
        assert panel._primary_doc is first
        panel._volumes = [object()]                # the GPU upload has not run offscreen
        panel._tool_mode = tool
        panel.set_active_volume_roi_id(1, doc=second)
        before = first.labels_3d.copy()
        with patch.object(QMessageBox, "information") as told, \
             patch.object(QMessageBox, "warning") as warned, \
             patch.object(panel, "_ray_pick_seed", return_value=seed):
            panel._on_canvas_mouse_press(_Press())
        assert told.call_count == 1 and warned.call_count == 0
        assert "another channel" in told.call_args.args[1]
        np.testing.assert_array_equal(first.labels_3d, before)
        assert not panel._drag_active
    finally:
        panel._volumes = []                        # the stand-in is not a real visual
        panel.close()


@pytest.mark.skipif(not VISPY_AVAILABLE, reason="vispy not installed")
def test_painting_a_3d_roi_of_the_shown_channel_still_works(qapp):
    from PySide6.QtWidgets import QMessageBox
    vol = np.full((3, 10, 10), 100, np.uint8)
    first, second = _doc("ch0", vol, ids=(0,)), _doc("ch1", vol, ids=(0,))
    panel = _panel([first, second], vol)
    try:
        panel._volumes = [object()]                # the GPU upload has not run offscreen
        panel._tool_mode = "paint"
        panel.set_active_volume_roi_id(1, doc=first)
        with patch.object(QMessageBox, "information") as told, \
             patch.object(panel, "_ray_pick_seed", return_value=(1, 5, 5)):
            panel._on_canvas_mouse_press(_Press())
        assert told.call_count == 0 and panel._drag_active
        assert first.labels_3d[1, 5, 5] == 1
    finally:
        panel._finish_drag(emit=False)
        panel._volumes = []                        # the stand-in is not a real visual
        panel.close()


def test_selecting_a_3d_roi_tells_the_view_its_channel(app, qapp):
    """The app passes the selected 3D ROI's document to the 3D view."""
    from unittest.mock import MagicMock
    from montaris.layers import VolumeROILayer
    vol = np.full((3, 10, 10), 100, np.uint8)
    first, second = _doc("ch0", vol, ids=(0,)), _doc("ch1", vol, ids=(0,))
    app.layer_stack.set_image(first.image_layer)
    app._documents = [first, second]
    app._active_doc_index = 0
    roi = VolumeROILayer(second, 1)
    app.layer_stack.roi_layers.append(roi)
    app._view3d_panel = MagicMock()
    try:
        app._on_layer_selected(roi)
        app._view3d_panel.set_active_volume_roi_id.assert_called_with(1, doc=second)
    finally:
        app._view3d_panel = None


def _wand_reference(vol, seed, tol):
    """The Wand's region before this change (flood over the whole volume)."""
    from skimage.segmentation import flood
    clipped = np.minimum(vol, int(vol[seed]))
    return flood(clipped, seed, tolerance=tol)


@pytest.mark.parametrize("start_radius", [1, 3, 48])
def test_wand_region_matches_flooding_the_whole_volume(monkeypatch, start_radius):
    import montaris.widgets.view_3d as v3d
    monkeypatch.setattr(v3d, "_WAND_START_RADIUS", start_radius)
    rng = np.random.default_rng(4)
    for trial in range(80):
        shape = tuple(int(v) for v in rng.integers(2, 16, 3))
        vol = rng.integers(0, 200, shape).astype(np.uint16)
        if trial % 3 == 0:                       # a bright winding tube, longer than the box
            z = int(rng.integers(0, shape[0]))
            vol[z, :, int(rng.integers(0, shape[2]))] = 900
            vol[z, int(rng.integers(0, shape[1])), :] = 900
        seed = tuple(int(rng.integers(0, s)) for s in shape)
        if trial % 3 == 0:
            bright = np.argwhere(vol == 900)
            seed = tuple(int(v) for v in bright[int(rng.integers(0, len(bright)))])
        tol = int(rng.choice([0, 20, 150, 900]))
        box, region = v3d._wand_region(vol, seed, tol)
        z0, z1, y0, y1, x0, x1 = box
        full = np.zeros(shape, bool)
        full[z0:z1, y0:y1, x0:x1] = region
        np.testing.assert_array_equal(full, _wand_reference(vol, seed, tol),
                                      err_msg=f"trial {trial}, seed {seed}, tol {tol}")


@pytest.mark.parametrize("big_ids", [False, True])
def test_layer_list_counts_each_3d_rois_voxels(app, qapp, big_ids):
    """The list's per-ROI sizes (nav bar) count each 3D ROI's voxels: counted
    a chunk of at most _CHUNK_VOXELS voxels at a time from the labelled
    voxels only; ids above 2^20
    take the unique-count path."""
    import montaris.widgets.layer_panel as lp
    from montaris.layers import VolumeROILayer
    vol = np.zeros((40, 9, 9), np.uint8)
    doc = _doc("stack", vol)
    if big_ids:
        doc.labels_3d = doc.labels_3d.astype(np.uint32)
        a, b = 2_000_000_001, 2_000_000_007
        for lid in (a, b):
            doc.labels_meta[lid] = {"name": f"R{lid}", "color": (1, 2, 3), "opacity": 255, "visible": True}
    else:
        a, b = doc.reserve_label_id(name="A"), doc.reserve_label_id(name="B")
    doc.labels_3d[0, 0:2, 0:3] = a                   # 6 voxels, first plane
    doc.labels_3d[39, 0:2, 0:3] = a                  # + 6 in the last plane (another chunk)
    doc.labels_3d[20, 5, 5:8] = b                    # 3 voxels
    app.layer_stack.set_image(doc.image_layer)
    app._documents = [doc]
    app._active_doc_index = 0
    for lid in (a, b):
        app.layer_stack.roi_layers.append(VolumeROILayer(doc, lid))
    real_unique = np.unique
    with patch.object(lp.np, "unique", wraps=real_unique) as unique_spy, \
         patch.object(app.layer_panel.nav_bar, "set_segments") as seg, \
         patch.object(type(app.layer_panel), "_CHUNK_VOXELS", 81 * 7):
        app.layer_panel.refresh()
    fracs = [round(f, 6) for f, _c, _i in seg.call_args.args[0]]
    assert fracs == [round(12 / 15, 6), round(3 / 15, 6)]
    assert unique_spy.called == big_ids


def _shader_lookup(cmap, slot):
    """The labels colormap's GLSL addressing, in numpy: slot -> the RGBA
    texel the shader reads. Division is done as a compiler may do it, by
    multiplying with a float32 reciprocal."""
    tex = np.asarray(cmap.texture_map_data)                   # (rows, width, 4)
    height, width = tex.shape[:2]
    f = np.float32
    s32 = np.asarray(slot).astype(f)
    row = np.floor((s32 + f(0.5)) * (f(1) / f(width)))
    col = s32 - row * f(width)
    x = (col + f(0.5)) * (f(1) / f(width))
    y = (row + f(0.5)) * (f(1) / f(height))
    return tex[np.floor(y * f(height)).astype(int), np.floor(x * f(width)).astype(int)]


def _toast_host():
    """A shown window with the app's toast manager, standing in for the app."""
    from PySide6.QtWidgets import QWidget
    from montaris.widgets.toast import ToastManager
    host = QWidget()
    host.resize(1000, 700)
    host.show()
    host.toast = ToastManager(host)
    return host


def _panel_listing(qapp, n_rois):
    """A 3D panel whose document lists ``n_rois`` 3D ROIs, after the panel's
    own deferred first build has run with nothing to warn about."""
    vol = np.zeros((2, 4, 4), np.uint8)
    doc = _doc("ch", vol)
    panel = _panel([doc], vol)
    qapp.processEvents()
    doc.labels_meta = {lid: {"name": f"R{lid}", "color": (200, 100, 50), "opacity": 255,
                             "visible": True} for lid in range(1, n_rois + 1)}
    doc.labels_3d[0, 0, 0:3] = (1, 2, 3)
    return panel


def _close_toast_host(host):
    from montaris.widgets.toast import ToastNotification
    for t in host.findChildren(ToastNotification):
        t.close()
    host.close()


@pytest.mark.skipif(not VISPY_AVAILABLE, reason="vispy not installed")
@pytest.mark.parametrize("ds", [(1, 1, 1), (2, 2, 2)])
@pytest.mark.parametrize("n_rois, warned", [(65535, False), (65536, True)])
def test_the_colour_warning_starts_where_the_16_bit_path_ends(qapp, n_rois, warned, ds):
    """Up to 65535 ROIs each voxel's slot is an exact 16-bit integer (the
    path test_each_3d_roi_is_drawn_in_its_own_colour checks). Past it, the
    app says once -- after the overlay is built, downsampled or not -- in a
    toast that fits its line, that some colours may be wrong."""
    from montaris.widgets.toast import ToastNotification
    host = _toast_host()
    panel = _panel_listing(qapp, n_rois)
    try:
        with patch.object(panel, "window", return_value=host):
            panel._last_total_ds_axes = ds
            panel._rebuild_labels_overlay()
            panel._rebuild_labels_overlay()                       # a second build
            assert host.findChildren(ToastNotification) == []     # not during the builds
            assert (panel._labels_texture_lut.dtype == np.uint16) != warned
            qapp.processEvents()
        toasts = host.findChildren(ToastNotification)
        assert len(toasts) == (1 if warned else 0)
        if warned:
            label = toasts[0]._label
            assert label.text() == "65,536 3D ROIs: some colours may be wrong"
            assert label.fontMetrics().horizontalAdvance(label.text()) <= label.contentsRect().width()
    finally:
        _close_toast_host(host)
        panel.close()


@pytest.mark.skipif(not VISPY_AVAILABLE, reason="vispy not installed")
@pytest.mark.parametrize("leave", ["close the 3D view", "hide the window"])
def test_the_colour_warning_is_dropped_if_the_3d_view_is_gone_first(qapp, leave):
    from montaris.widgets.toast import ToastNotification
    host = _toast_host()
    panel = _panel_listing(qapp, 65536)
    try:
        with patch.object(panel, "window", return_value=host):
            panel._rebuild_labels_overlay()                       # the warning is queued
            if leave == "close the 3D view":
                panel.release_gl()                                # what the app's teardown does
            else:
                host.hide()
            qapp.processEvents()
        assert host.findChildren(ToastNotification) == []
    finally:
        _close_toast_host(host)
        panel.close()


@pytest.mark.skipif(not VISPY_AVAILABLE, reason="vispy not installed")
def test_a_huge_palette_fits_the_gpus_texture_limit():
    """Over a million slots: the table widens towards a square instead of
    growing 256 wide and thousands tall (GL_MAX_TEXTURE_SIZE can be 4096)."""
    from montaris.widgets.view_3d import _labels_colormap
    n = 1_048_577
    colors = np.zeros((n, 4), np.float32)
    marks = (0, 255, 256, 1025, 524_287, n - 1)
    for k, s in enumerate(marks):
        colors[s] = (k / 10.0, 0.5, 1.0 - k / 10.0, 1.0)
    cmap = _labels_colormap(colors)
    height, width = np.asarray(cmap.texture_map_data).shape[:2]
    assert max(height, width) <= 4096 and height * width >= n
    np.testing.assert_allclose(_shader_lookup(cmap, np.array(marks)), colors[list(marks)])


@pytest.mark.skipif(not VISPY_AVAILABLE, reason="vispy not installed")
@pytest.mark.parametrize("palette_size", [1, 20, 100, 195, 255, 256, 600, 800, 1024, 4000, 65535])
def test_each_3d_roi_is_drawn_in_its_own_colour(qapp, palette_size):
    """Emulates the GPU lookup: the slot read from its normalized uint8/uint16
    texel, rescaled by the labels' colour limits, then the colormap's own
    lookup (one texel per slot, floor(t * slots)). Every slot must land on
    its own colour and alpha. (On GQR183, 34 of 195 ROIs were drawn in a
    neighbour's colour with limits (0, P) and vispy's 1024-colour table; in
    emulation the centred limits alone still lost 103 of 800.)"""
    import montaris.widgets.view_3d as v3d
    vol = np.zeros((2, 4, 4), np.uint8)
    panel = _panel([_doc("ch", vol)], vol)
    try:
        rng = np.random.default_rng(palette_size)
        meta = {lid: {"name": f"R{lid}", "color": tuple(int(v) for v in rng.integers(0, 256, 3)),
                      "opacity": int(rng.integers(1, 256)), "visible": True}
                for lid in range(1, palette_size + 1)}
        _lut, cmap, p = panel._build_labels_colormap_and_lut(meta, palette_size)
        assert p == palette_size
        expected = np.asarray(cmap.colors.rgba)              # entry s = slot s's colour
        table = np.asarray(cmap.texture_map_data).reshape(-1, 4)[:len(expected)]
        np.testing.assert_allclose(table, expected)
        top = 255.0 if palette_size <= 255 else 65535.0      # uint8 / uint16 texture
        c0, c1 = v3d._labels_clim(palette_size)
        s = np.arange(palette_size + 1, dtype=np.float64)
        t = ((s / top).astype(np.float32) - np.float32(c0 / top)) / np.float32((c1 - c0) / top)
        n = len(expected)
        slot = np.clip(np.floor(t.astype(np.float32) * np.float32(n)), 0, n - 1).astype(int)
        wrong = np.flatnonzero(slot != np.arange(n))
        assert wrong.size == 0, f"slots drawn in another colour: {wrong.tolist()[:10]}"
        # each slot lands near its middle: GPU rounding cannot tip it over
        off = np.abs(t.astype(np.float32) * np.float32(n) - (np.arange(n) + 0.5))
        assert off.max() < 0.1
        drawn = _shader_lookup(cmap, slot)                    # the texel the shader reads
        np.testing.assert_allclose(drawn, expected)
        np.testing.assert_allclose(cmap.map(t), expected)    # the CPU map agrees
    finally:
        panel.close()


@pytest.mark.skipif(not VISPY_AVAILABLE, reason="vispy not installed")
def test_painting_after_the_selected_3d_roi_was_deleted_asks_for_one(app, qapp):
    """The second channel's ROI is selected, then deleted from the list: the
    tools must ask for a selection, not refuse it as another channel's."""
    from PySide6.QtWidgets import QMessageBox
    from montaris.layers import VolumeROILayer
    vol = np.full((3, 10, 10), 100, np.uint8)
    first, second = _doc("ch0", vol, ids=(0,)), _doc("ch1", vol, ids=(0,))
    app.layer_stack.set_image(first.image_layer)
    app._documents = [first, second]
    app._active_doc_index = 0
    keep, doomed = VolumeROILayer(first, 1), VolumeROILayer(second, 1)
    app.layer_stack.roi_layers.extend([keep, doomed])
    app.layer_panel.refresh()
    panel = _panel([first, second], vol)
    try:
        panel._layer_stack = lambda: app.layer_stack   # hosted in the app
        panel._volumes = [object()]
        panel._tool_mode = "paint"
        panel.set_active_volume_roi_id(1, doc=second)
        lp = app.layer_panel
        lp.list_widget.setCurrentRow(lp.row_for_roi_index(app.layer_stack.roi_layers.index(doomed)))
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            lp._remove_selected()                       # the list's Delete
        assert doomed not in app.layer_stack.roi_layers
        before = first.labels_3d.copy()
        with patch.object(QMessageBox, "information") as told, \
             patch.object(panel, "_ray_pick_seed", return_value=(1, 6, 6)):
            panel._on_canvas_mouse_press(_Press())
        assert told.call_count == 1 and "No 3D ROI selected" in told.call_args.args[1]
        np.testing.assert_array_equal(first.labels_3d, before)
    finally:
        panel._volumes = []
        panel.close()


@pytest.mark.skipif(not VISPY_AVAILABLE, reason="vispy not installed")
def test_showing_an_roi_after_all_were_hidden_shows_current_voxels(qapp):
    """Hide every ROI, change voxels (an undo, a Fill), show one again: the
    overlay must hold the current voxels, not the ones from before hiding."""
    vol = np.zeros((3, 10, 10), np.uint8)
    doc = _doc("ch", vol, ids=(0,))
    panel = _panel([doc], vol)
    try:
        panel._rebuild_labels_overlay()
        assert panel._labels_volume is not None
        doc.labels_meta[1]["visible"] = False
        panel._rebuild_labels_overlay()                    # all hidden
        doc.labels_3d[2, 8, 8] = 1                         # changed while hidden
        panel.refresh_labels()
        doc.labels_meta[1]["visible"] = True
        panel.refresh_labels_meta_only()                    # the tick box
        shown = panel._labels_volume._last_data
        assert shown[2, 8, 8] == panel._labels_texture_lut[1] != 0
    finally:
        panel.close()


@pytest.mark.skipif(not VISPY_AVAILABLE, reason="vispy not installed")
@pytest.mark.parametrize("channels", [1, 2])
def test_tool_bar_names_the_edited_channel_when_there_are_several(qapp, channels):
    vol = np.zeros((3, 6, 6), np.uint8)
    docs = [_doc(f"ch{i}", vol) for i in range(channels)]
    panel = _panel(docs, vol)
    try:
        assert panel._edit_target_label.isHidden() == (channels == 1)
        assert "ch0" in panel._edit_target_label.text()
    finally:
        panel.close()


@pytest.mark.skipif(not VISPY_AVAILABLE, reason="vispy not installed")
def test_a_long_channel_name_is_shortened_in_the_tool_bar(qapp):
    """Real names are over 110 characters; the label must not widen the tool row."""
    stem = ("GQR183_s02_eGFP_cellfill_PSD93SiRHalo_PSD93JF552Halo_eGFPfill_bottom_"
            "100x_100nmstep_10mthick_CrotexVIS_27072025-1")
    vol = np.zeros((3, 6, 6), np.uint8)
    panel = _panel([_doc(f"{stem}_ch0", vol), _doc(f"{stem}_ch1", vol)], vol)
    try:
        label = panel._edit_target_label
        assert label.sizeHint().width() < 300
        assert label.text().endswith("_ch0")              # the part that tells channels apart
        assert f"{stem}_ch0" in label.toolTip()
    finally:
        panel.close()


@pytest.mark.skipif(not VISPY_AVAILABLE, reason="vispy not installed")
def test_a_channel_name_with_markup_shows_whole_in_the_tooltip(qapp):
    from PySide6.QtGui import QTextDocument
    vol = np.zeros((3, 6, 6), np.uint8)
    panel = _panel([_doc("a<b>c_ch0", vol), _doc("a<b>c_ch1", vol)], vol)
    try:
        shown = QTextDocument()
        shown.setHtml(panel._edit_target_label.toolTip())      # how Qt draws a rich tooltip
        assert "Editing: a<b>c_ch0" in shown.toPlainText()
    finally:
        panel.close()


def _rows_by_doc(panel):
    """{document name: (tooltip, greyed)} for the listed 3D ROI rows."""
    out = {}
    for row in range(panel.list_widget.count()):
        item = panel.list_widget.item(row)
        roi = panel._roi_for_list_item(item)
        if roi is not None:
            out[roi._doc.name] = (item.toolTip(),
                                  item.foreground().color().name() == "#888888")
    return out


def test_list_greys_out_other_channels_3d_rois(app, qapp):
    from montaris.layers import VolumeROILayer
    vol = np.zeros((3, 6, 6), np.uint8)
    first, second = _doc("ch0", vol, ids=(0,)), _doc("ch1", vol, ids=(0,))
    app.layer_stack.set_image(first.image_layer)
    app._documents = [first, second]
    for d in (first, second):
        app.layer_stack.roi_layers.append(VolumeROILayer(d, 1))
    panel = app.layer_panel
    try:
        panel.set_3d_mode(True, edit_doc=first)
        rows = _rows_by_doc(panel)
        assert rows["ch0"] == ("", False) and "another channel" in rows["ch1"][0]
        assert rows["ch1"][1]                                 # greyed
        panel.set_3d_mode(True)                               # no edit doc (one z-stack): nothing greyed
        assert all(tip == "" and not grey for tip, grey in _rows_by_doc(panel).values())
    finally:
        panel.set_3d_mode(False)


def test_opening_the_3d_view_passes_the_selected_rois_channel(app, qapp, monkeypatch):
    """An ROI selected in 2D, then 3D opened: the 3D view gets that ROI's
    channel, the other channel's 3D ROIs are greyed while 3D is open and
    cleared after, and the list is rebuilt once each way."""
    import montaris.widgets.view_3d as v3d
    from PySide6.QtWidgets import QWidget
    from montaris.layers import VolumeROILayer
    calls = []

    class _Sig:
        def connect(self, _fn):
            pass

    class _FakePanel(QWidget):
        label_added = _Sig()
        undo_pushed = _Sig()

        def __init__(self, parent=None, **_k):
            super().__init__(parent)

        def capture_state(self):
            return None

        def apply_state(self, _s):
            pass

        def release_gl(self):
            pass

        def set_active_volume_roi_id(self, lid, doc=None):
            calls.append((lid, doc))

        def edit_doc_if_several(self):
            return first

    monkeypatch.setattr(v3d, "VISPY_AVAILABLE", True)
    monkeypatch.setattr(v3d, "channels_from_documents", lambda _d: [("ch0", object())])
    monkeypatch.setattr(v3d, "View3DPanel", _FakePanel)
    vol = np.full((3, 10, 10), 100, np.uint8)
    first, second = _doc("ch0", vol, ids=(0,)), _doc("ch1", vol, ids=(0,))
    app.layer_stack.set_image(first.image_layer)
    app._documents = [first, second]
    app._active_doc_index = 0
    roi = VolumeROILayer(second, 1)
    app.layer_stack.roi_layers.append(roi)
    app.layer_stack.roi_layers.append(VolumeROILayer(first, 1))
    app._on_layer_selected(roi)                  # chosen in 2D, before the 3D view exists
    from montaris.widgets.layer_panel import LayerPanel
    real_refresh = LayerPanel.refresh
    with patch.object(LayerPanel, "refresh", autospec=True, side_effect=real_refresh) as rebuilds:
        app._open_view_3d()
        opened = rebuilds.call_count
        rows_3d = _rows_by_doc(app.layer_panel)
        app._open_view_3d()                      # back to 2D
        closed = rebuilds.call_count - opened
    assert calls == [(1, second)]
    assert "another channel" in rows_3d["ch1"][0] and rows_3d["ch1"][1]
    assert rows_3d["ch0"] == ("", False)
    assert opened == 1 and closed == 1           # one list rebuild each way
    assert all(tip == "" and not grey for tip, grey in _rows_by_doc(app.layer_panel).values())


def test_layer_list_counts_a_single_huge_plane_in_chunks_and_id_0(app, qapp):
    """A one-plane stack is still counted a chunk at a time; an imported ROI
    numbered 0 gets the background's count, and one with a negative number
    (a sidecar can hold one) gets none."""
    import montaris.widgets.layer_panel as lp
    from montaris.layers import VolumeROILayer
    vol = np.zeros((1, 4, 9), np.uint8)
    doc = _doc("plane", vol)
    a = doc.reserve_label_id(name="A")
    doc.labels_3d[0, 0:2, :] = a                     # 18 voxels
    doc.labels_3d[0, 2, 0:3] = a                     # + 3: ends mid-chunk (part ROI, part background)
    doc.labels_meta[0] = {"name": "zero", "color": (9, 9, 9), "opacity": 255, "visible": True}
    doc.labels_meta[-3] = {"name": "minus", "color": (9, 9, 9), "opacity": 255, "visible": True}
    app.layer_stack.set_image(doc.image_layer)
    app._documents = [doc]
    for lid in (a, 0, -3):
        app.layer_stack.roi_layers.append(VolumeROILayer(doc, lid))
    sizes = []
    real_bincount = np.bincount

    def spy(x, *args, **kwargs):
        sizes.append(np.asarray(x).size)
        return real_bincount(x, *args, **kwargs)

    with patch.object(type(app.layer_panel), "_CHUNK_VOXELS", 8), \
         patch.object(lp.np, "bincount", side_effect=spy), \
         patch.object(app.layer_panel.nav_bar, "set_segments") as seg:
        app.layer_panel.refresh()
    assert sizes and max(sizes) <= 8
    fracs = [round(f, 6) for f, _c, _i in seg.call_args.args[0]]
    # id 0: the 15 background voxels; id -3: none (drawn at the minimum 1)
    assert fracs == [round(21 / 37, 6), round(15 / 37, 6), round(1 / 37, 6)]


@pytest.mark.skipif(not VISPY_AVAILABLE, reason="vispy not installed")
@pytest.mark.parametrize("tool", ["fill", "wand"])
@pytest.mark.parametrize("hide", [{"visible": False}, {"opacity": 0}])
def test_an_edit_while_every_roi_is_hidden_uploads_nothing_and_shows_later(qapp, tool, hide):
    vol = np.full((3, 10, 10), 100, np.uint8)
    vol[1, 6:8, 6:8] = 250
    doc = _doc("ch", vol, ids=(0, 3))                 # ROI 1 at row 2, ROI 2 at row 5
    panel = _panel([doc], vol)
    try:
        panel._rebuild_labels_overlay()
        shown = {k: dict(m) for k, m in doc.labels_meta.items()}
        for meta in doc.labels_meta.values():
            meta.update(hide)
        panel.refresh_labels_meta_only()
        panel.set_active_volume_roi_id(1, doc=doc)
        uploads = []
        real_set_data = panel._labels_volume._texture.set_data
        panel._labels_volume._texture.set_data = lambda *a, **k: (uploads.append(1), real_set_data(*a, **k))
        seed = (1, 5, 2) if tool == "fill" else (1, 6, 6)
        (panel._run_fill if tool == "fill" else panel._run_wand)(seed)
        assert doc.labels_3d[seed] == 1                    # the edit happened
        assert uploads == []                               # but nothing was uploaded
        doc.labels_meta[1].update(visible=True, opacity=shown[1]["opacity"])
        panel.refresh_labels_meta_only()
        assert panel._labels_volume._last_data[seed] == panel._labels_texture_lut[1]
    finally:
        panel.close()


def _fill_recording_labelled_sizes(labels, seed):
    """Run _fill_component, recording the voxel count of every array it labels."""
    import scipy.ndimage as ndi
    from montaris.widgets.view_3d import _fill_component
    real_label = ndi.label
    sizes = []

    def spy(arr, *a, **k):
        sizes.append(np.asarray(arr).size)
        return real_label(arr, *a, **k)

    with patch.object(ndi, "label", side_effect=spy):
        got = _fill_component(labels, 0, seed)
    return got, sizes


def test_background_fill_reaching_outside_the_box_labels_only_the_box():
    """The box around the labels covers most of the stack and the region
    leaves it: the box is labelled and the outside piece added on -- no
    array larger than the box is ever labelled."""
    labels = np.zeros((4, 8, 128), np.uint16)
    labels[:, :, 10] = 3                                 # a wall
    labels[0, 0, 2] = 4
    labels[0, 0, 127] = 4
    seed = (1, 3, 1)
    got, sizes = _fill_recording_labelled_sizes(labels, seed)
    want = _fill_reference(labels, seed)
    assert sizes and max(sizes) <= 4 * 8 * 127           # never more than the box (x 1..127)
    assert tuple(got[0]) == tuple(int(v) for v in want[0])
    np.testing.assert_array_equal(got[1], want[1])


def test_background_fill_in_a_box_half_the_stack_labels_only_the_box():
    """A hole, and background that is refused, in a box exactly half the
    stack: never a whole-stack labelling."""
    labels = np.zeros((4, 8, 128), np.uint16)
    labels[0, 0, 0] = 5
    labels[3, 7, 62] = 5                                 # box x 0..64: half the stack
    labels[1:4, 1:4, 1:4] = 6
    labels[2, 2, 2] = 0                                  # a one-voxel hole
    got, sizes = _fill_recording_labelled_sizes(labels, (2, 2, 2))
    assert sizes and max(sizes) <= 4 * 8 * 64
    assert got[0] == (2, 3, 2, 3, 2, 3) and got[1].sum() == 1
    got, sizes = _fill_recording_labelled_sizes(labels, (1, 3, 63))
    assert sizes and max(sizes) <= 4 * 8 * 64
    assert got is None                                   # it reaches half the stack
    assert _fill_reference(labels, (1, 3, 63)) is None


@pytest.mark.parametrize("shape, region", [
    ((10, 10, 10), (8, 8, 10)),      # box short of the volume on two axes
    ((10, 10, 30), (8, 8, 28)),      # ... and on all three
])
@pytest.mark.parametrize("seed_n", range(3))
def test_background_fill_leaving_a_box_short_on_several_axes_matches_labelling(
        shape, region, seed_n):
    """The box's outside is one connected piece: a region that leaves the
    box is its part in the box plus that whole piece (nothing larger than
    the box is labelled)."""
    from montaris.widgets.view_3d import _fill_component
    rng = np.random.default_rng(200 + seed_n)
    labels = np.zeros(shape, np.uint16)
    rz, ry, rx = region
    labels[:rz, :ry, :rx] = rng.choice([0, 7], size=region, p=[0.2, 0.8])
    labels[rz - 1, ry - 1, rx - 1] = 7                     # the box ends where planned
    labels[0, 0, 0] = 7
    zs, ys, xs = np.nonzero(labels[:rz, :ry, :rx] == 0)
    k = rng.integers(len(zs))
    for seed in ((rz, 0, 0), (int(zs[k]), int(ys[k]), int(xs[k]))):
        got, sizes = _fill_recording_labelled_sizes(labels, seed)
        want = _fill_reference(labels, seed)
        assert sizes and max(sizes) <= (rz + 1) * (ry + 1) * min(shape[2], rx + 1)   # the box at most
        if seed[0] == rz:
            assert want is not None                    # the add-the-outside path runs
        if want is None:
            assert got is None
        else:
            assert tuple(got[0]) == tuple(int(v) for v in want[0])
            np.testing.assert_array_equal(got[1], want[1])


@pytest.mark.skipif(not VISPY_AVAILABLE, reason="vispy not installed")
def test_opening_the_real_3d_view_greys_the_other_channels_rois(app, qapp):
    """The real View3DPanel, not a stand-in: with two z-stack channels the
    list greys the second channel's 3D ROIs, and clears that on leaving."""
    from montaris.layers import VolumeROILayer
    vol = np.zeros((4, 8, 9), np.uint8)
    first, second = _doc("ch0", vol, ids=(0,)), _doc("ch1", vol, ids=(0,))
    app.layer_stack.set_image(first.image_layer)
    app._documents = [first, second]
    app._active_doc_index = 0
    for d in (first, second):
        app.layer_stack.roi_layers.append(VolumeROILayer(d, 1))
    app._open_view_3d()
    try:
        assert app._view3d_panel is not None
        rows = _rows_by_doc(app.layer_panel)
        assert rows["ch1"][1] and "another channel" in rows["ch1"][0]
        assert rows["ch0"] == ("", False)
    finally:
        app._open_view_3d()                      # back to 2D
    assert app._view3d_panel is None
    assert all(tip == "" and not grey for tip, grey in _rows_by_doc(app.layer_panel).values())
