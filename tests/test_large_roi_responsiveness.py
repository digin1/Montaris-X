"""Responsiveness when editing very large ROIs such as MB and CP (striatum).

Measured on test.tif + test.zip (MB 2.5 M px, CP 3.6 M px): selecting a big
ROI rendered it at full resolution twice, showing/hiding one ROI re-rendered
all of them, the thick outline cost ~18 dilation passes over the whole ROI box
when zoomed out, and every image redraw made an extra full copy (now skipped
on Windows, X11 at 24/32-bit, and offscreen; macOS and Wayland still copy).
These tests pin the cheaper behaviour, and fixes for what could be drawn
wrongly when something changes while a full refresh pumps events (a show/hide,
Show All, a selection, a move, a delete, an opacity change), while an ROI is
culled off-screen (edited, emptied or hidden before it is panned back into
view) or drawn at a zoom the view only passed through; and that a full refresh
is not run again when nothing it drew needs redoing.
Bench: tests/bench_large_roi_lag.py.
"""
from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QTransform
from PySide6.QtWidgets import QApplication

from montaris.layers import ImageLayer, ROILayer


def _thick_edge_reference(mask, thickness=1):
    """The outline algorithm before this change (kept as the reference)."""
    from scipy.ndimage import binary_dilation, generate_binary_structure
    from montaris.canvas import _compute_edge
    if thickness <= 1:
        return _compute_edge(mask)
    pad = thickness
    padded = np.pad(mask, pad, mode='constant', constant_values=0)
    thin = _compute_edge(padded)
    struct = generate_binary_structure(2, 1)
    thick = binary_dilation(thin, structure=struct, iterations=thickness - 1)
    exterior = binary_dilation(padded > 0, structure=struct, iterations=thickness - 1)
    return (thick & exterior)[pad:-pad, pad:-pad]


def test_thick_outline_is_unchanged_across_blocks(monkeypatch):
    """Blocks with a halo give the same outline as one pass over the box."""
    import montaris.canvas as canvas_mod
    monkeypatch.setattr(canvas_mod, "_THICK_EDGE_BLOCK", 7)
    rng = np.random.default_rng(4)
    for trial in range(60):
        h, w = (int(v) for v in rng.integers(1, 45, 2))
        mask = (rng.random((h, w)) < rng.random()).astype(np.uint8)
        if trial % 9 == 0:
            mask[:] = 0
            mask[h // 2, : w // 3] = 1      # edge in a few blocks only
        for thickness in (2, 3, 4, 10):
            np.testing.assert_array_equal(
                canvas_mod._compute_thick_edge(mask, thickness),
                _thick_edge_reference(mask, thickness),
                err_msg=f"trial {trial}, thickness {thickness}")


def test_thick_outline_is_unchanged():
    from montaris.canvas import _compute_thick_edge
    rng = np.random.default_rng(1)
    for trial in range(120):
        h, w = (int(v) for v in rng.integers(1, 50, 2))
        mask = (rng.random((h, w)) < rng.random()).astype(np.uint8)
        if trial % 7 == 0:
            mask[:] = 0
        if trial % 11 == 0:
            mask[:] = 1
        for thickness in (1, 2, 3, 4, 10, 25):
            np.testing.assert_array_equal(
                _compute_thick_edge(mask, thickness), _thick_edge_reference(mask, thickness),
                err_msg=f"trial {trial}, thickness {thickness}")


@pytest.fixture
def zoomed_out_app(app):
    """Two big ROIs on a 600 x 800 image, zoomed out so inactive ROIs use a low LOD."""
    app.layer_stack.set_image(ImageLayer("img", np.zeros((600, 800), dtype=np.uint8)))
    a, b = ROILayer("A", 800, 600), ROILayer("B", 800, 600)
    a.mask[50:500, 50:380] = 1
    b.mask[80:560, 420:760] = 1
    app.layer_stack.add_roi(a)
    app.layer_stack.add_roi(b)
    app.canvas.refresh_image()
    app.canvas.setTransform(QTransform.fromScale(0.1, 0.1))
    app.canvas.refresh_overlays()
    app.layer_panel.refresh()
    QApplication.processEvents()
    assert app.canvas._current_lod_level() > 0
    return app, a, b


def _count_renders(app):
    from montaris.canvas import ImageCanvas
    calls = []
    real = ImageCanvas._refresh_roi_item

    def counting(self, roi, index, *args, **kwargs):
        lod = kwargs.get("lod_level", args[1] if len(args) > 1 else 0)
        calls.append((roi.name, lod))
        return real(self, roi, index, *args, **kwargs)

    return calls, patch.object(ImageCanvas, "_refresh_roi_item", counting)


def test_selecting_an_roi_renders_it_once_at_full_resolution(zoomed_out_app):
    app, a, b = zoomed_out_app
    app._select_roi_layer(a)
    QApplication.processEvents()
    calls, spy = _count_renders(app)
    with spy:
        app._select_roi_layer(b)
        QApplication.processEvents()
    assert calls.count(("B", 0)) == 1, calls          # was twice
    assert app.canvas._roi_items[id(b)].scale() == 1  # at full resolution to paint on


def test_selecting_through_the_selection_model_renders_once(zoomed_out_app):
    """Select-tool click / Ctrl-click path: SelectionModel.set -> canvas."""
    app, a, b = zoomed_out_app
    app.canvas._selection.set([a])
    QApplication.processEvents()
    calls, spy = _count_renders(app)
    with spy:
        app.canvas._selection.set([b])
        QApplication.processEvents()
    assert app.canvas._active_layer is b
    assert calls.count(("B", 0)) == 1, calls          # was twice
    assert app.canvas._roi_items[id(b)].scale() == 1


def _run_viewport_check(canvas):
    """Run the debounced viewport/LOD check now, as its timer would."""
    canvas._schedule_viewport_lod_check()             # creates the batch timer
    canvas._lod_timer.stop()
    canvas._on_viewport_changed_lod()


def _refresh_with_a_click_midway(app, click):
    """Run a full refresh_overlays() that calls ``click()`` at its first event
    pump, as a user click during the refresh would."""
    import montaris.core.busy as busy
    real = busy.should_process_events
    state = {"done": False}

    def pump_and_click(last):
        if not state["done"]:
            state["done"] = True
            click()
        return real(last)

    with patch.object(busy, "should_process_events", pump_and_click), \
         patch("montaris.canvas.should_process_events", pump_and_click):
        app.canvas.refresh_overlays()
    assert state["done"]


def _tick(app, roi_index, on):
    panel = app.layer_panel
    panel.list_widget.item(panel.row_for_roi_index(roi_index)).setCheckState(
        Qt.Checked if on else Qt.Unchecked)
    QApplication.processEvents()


def _overlay_pixels(app, rois):
    out = []
    for r in rois:
        item = app.canvas._roi_items.get(id(r))
        out.append(None if item is None or not item.isVisible()
                   else (item.pos().x(), item.pos().y(), item.scale(), item.image().copy()))
    return out


def test_toggling_one_rois_visibility_redraws_only_that_roi(zoomed_out_app):
    app, a, b = zoomed_out_app
    canvas = app.canvas
    a_image = canvas._roi_items[id(a)].image()
    calls, spy = _count_renders(app)
    with spy:
        _tick(app, 1, False)                          # B
        assert not b.visible and not canvas._roi_items[id(b)].isVisible()
        assert calls == [], calls                     # hiding renders nothing
        _tick(app, 1, True)
    lod = 0 if b is canvas._active_layer else canvas._current_lod_level()
    assert b.visible and canvas._roi_items[id(b)].isVisible()
    assert calls == [("B", lod)], calls               # once, at the zoom's LOD
    assert canvas._roi_items[id(b)].scale() == 1 << lod
    assert canvas._roi_items[id(a)].image() is a_image  # A untouched, by either render path


def test_toggle_after_zooming_within_one_lod_matches_a_full_refresh(zoomed_out_app):
    """Outline width follows the zoom; a re-shown ROI must match its neighbours."""
    app, a, b = zoomed_out_app
    canvas = app.canvas
    app.layer_stack.fill_mode = "boundary"
    # LOD 1 halves the overlay, so the drawn outline is round(1 / zoom) // 2 px
    canvas.setTransform(QTransform.fromScale(0.26, 0.26))  # LOD 1, outline 4 -> 2 px
    canvas.refresh_overlays()
    canvas.setTransform(QTransform.fromScale(0.45, 0.45))  # still LOD 1, 2 -> 1 px
    assert canvas._current_lod_level() == 1
    _tick(app, 1, False)
    _tick(app, 1, True)
    after_toggle = _overlay_pixels(app, [a, b])
    canvas.refresh_overlays()
    assert after_toggle == _overlay_pixels(app, [a, b])


def test_showing_an_off_screen_roi_waits_until_it_is_in_view(zoomed_out_app):
    app, a, b = zoomed_out_app
    canvas = app.canvas
    app._select_roi_layer(a)
    canvas.setTransform(QTransform.fromScale(4, 4))
    canvas.centerOn(60, 60)                            # B (x 420-760) out of view
    canvas.refresh_overlays()
    QApplication.processEvents()
    _tick(app, 1, False)
    calls, spy = _count_renders(app)
    with spy:
        _tick(app, 1, True)
        assert calls == [] and not canvas._roi_items[id(b)].isVisible()
        canvas.centerOn(590, 320)
        _run_viewport_check(canvas)
    assert canvas._roi_items[id(b)].isVisible()
    assert ("B", 0) in calls


def test_showing_a_kept_roi_after_closing_the_image_draws_nothing(zoomed_out_app):
    app, a, b = zoomed_out_app
    app.canvas.setTransform(QTransform.fromScale(1.0, 1.0))
    app._select_roi_layer(a)                          # A drawn at full resolution
    QApplication.processEvents()
    _tick(app, 1, False)
    with patch("montaris.widgets.alert_modal.AlertModal.confirm", return_value="Keep ROIs"):
        app.close_image()
    QApplication.processEvents()
    assert app.layer_stack.image_layer is None and b in app.layer_stack.roi_layers
    _tick(app, 1, True)
    assert b.visible
    assert not any(item.isVisible() for item in app.canvas._roi_items.values())
    app.canvas.setTransform(QTransform.fromScale(0.3, 0.3))  # another LOD level (1)
    _run_viewport_check(app.canvas)
    app._select_roi_layer(b)                          # a real selection change: A and B redrawn
    QApplication.processEvents()
    assert not any(item.isVisible() for item in app.canvas._roi_items.values())
    app._select_roi_layer(a)                          # A selected again for the edit below
    QApplication.processEvents()
    assert not any(item.isVisible() for item in app.canvas._roi_items.values())
    a.mask[100:110, 100:110] = 0                      # an edit with no image
    app.canvas.refresh_dirty_region(a, (100, 110, 100, 110))
    assert not any(item.isVisible() for item in app.canvas._roi_items.values())


def test_a_queued_paint_update_does_not_reshow_a_hidden_roi(zoomed_out_app):
    """First stroke on an empty ROI, unticked before its queued render drains."""
    app, a, b = zoomed_out_app
    canvas = app.canvas
    c = ROILayer("C", 800, 600)                       # empty: no overlay item yet
    app.layer_stack.add_roi(c)
    app.layer_panel.refresh()
    app._select_roi_layer(c)
    QApplication.processEvents()
    assert id(c) not in canvas._roi_items
    canvas._stroke_in_progress = True
    try:
        c.mask[20:30, 430:440] = 1                    # painted, render queued
        c.invalidate_bbox()
        canvas.refresh_active_overlay_partial(c, (20, 30, 430, 440))
        _tick(app, 2, False)
        canvas._flush_dirty()
        assert not (id(c) in canvas._roi_items and canvas._roi_items[id(c)].isVisible())
        c.mask[30:40, 430:440] = 1                    # painted while hidden
        c.invalidate_bbox()
        canvas.refresh_active_overlay_partial(c, (30, 40, 430, 440))
        canvas._flush_dirty()
        assert not (id(c) in canvas._roi_items and canvas._roi_items[id(c)].isVisible())
    finally:
        canvas._stroke_in_progress = False
    _tick(app, 2, True)
    item = canvas._roi_items[id(c)]
    assert item.isVisible() and item.scale() == 1
    for y in (25, 35):                                # both edits are drawn
        px = item.image().pixelColor(435 - int(item.pos().x()), y - int(item.pos().y()))
        assert px.alpha() > 0, y


def test_toolbar_eye_button_hides_and_shows_the_active_roi(zoomed_out_app):
    app, a, b = zoomed_out_app
    app._select_roi_layer(b)
    QApplication.processEvents()
    app._toggle_active_visibility()
    assert not b.visible and not app.canvas._roi_items[id(b)].isVisible()
    app._toggle_active_visibility()
    assert b.visible and app.canvas._roi_items[id(b)].isVisible()


def test_tick_box_refreshes_the_3d_overlay(zoomed_out_app):
    from unittest.mock import MagicMock
    app, a, b = zoomed_out_app
    panel3d = MagicMock()
    app._view3d_panel = panel3d
    try:
        _tick(app, 1, False)
        panel3d.refresh_labels_meta_only.assert_called_once()
    finally:
        app._view3d_panel = None


@pytest.mark.parametrize("shape", [(30, 40), (30, 40, 3), (30, 40, 4)])
def test_numpy_to_qpixmap_matches_and_owns_its_pixels(qapp, shape):
    from montaris.canvas import numpy_to_qimage, numpy_to_qpixmap
    rng = np.random.default_rng(2)
    base = rng.integers(0, 256, (shape[0], shape[1] * 2) + shape[2:], dtype=np.uint8)
    arr = base[:, ::2]                                # non-contiguous input
    expected = numpy_to_qimage(arr).convertToFormat(
        numpy_to_qpixmap(arr).toImage().format())
    work = np.array(arr)
    pixmap = numpy_to_qpixmap(work)
    work[:] = 0                                       # the pixmap must not share this memory
    got = pixmap.toImage()
    for y, x in ((0, 0), (shape[0] - 1, shape[1] - 1), (shape[0] // 2, shape[1] // 3)):
        assert got.pixel(x, y) == expected.pixel(x, y), (y, x)


@pytest.mark.parametrize("make", [
    lambda rng: rng.integers(0, 65535, (600, 800), dtype=np.uint16),          # scaled into a temp uint8
    lambda rng: rng.integers(0, 256, (600, 1600, 3), dtype=np.uint8)[:, ::2],  # strided -> temp copy
])
def test_numpy_to_qpixmap_keeps_its_temporary_buffer_alive(qapp, make):
    from montaris.canvas import numpy_to_qimage, numpy_to_qpixmap
    arr = make(np.random.default_rng(3))
    got = numpy_to_qpixmap(arr).toImage()
    expected = numpy_to_qimage(arr).convertToFormat(got.format())
    for y, x in ((0, 0), (599, 799), (300, 267)):
        assert got.pixel(x, y) == expected.pixel(x, y), (y, x)


@pytest.mark.parametrize("platform, depth", [("cocoa", 24), ("xcb", 8)])
def test_numpy_to_qpixmap_copies_first_where_the_pixmap_may_share(qapp, platform, depth):
    """With a backend that keeps the image it is given, the image handed over
    must own its pixels."""
    from types import SimpleNamespace
    import montaris.canvas as canvas_mod
    work = np.random.default_rng(5).integers(0, 256, (30, 40), dtype=np.uint8)
    expected = canvas_mod.numpy_to_qimage(work)
    screen = SimpleNamespace(depth=lambda: depth)
    keeps_the_image = SimpleNamespace(fromImage=lambda image: image)
    with patch.object(canvas_mod.QGuiApplication, "platformName", return_value=platform), \
         patch.object(canvas_mod.QGuiApplication, "primaryScreen", return_value=screen), \
         patch.object(canvas_mod, "QPixmap", keeps_the_image):
        got = canvas_mod.numpy_to_qpixmap(work)
    work[:] = 0                                       # an image over `work` now reads 0
    for y, x in ((0, 0), (29, 39), (15, 13)):
        assert got.pixel(x, y) == expected.pixel(x, y), (y, x)


@pytest.fixture
def six_roi_app(app):
    """Six overlapping on-screen ROIs: a full refresh takes the threaded,
    event-pumping path."""
    app.layer_stack.set_image(ImageLayer("img", np.zeros((300, 400), dtype=np.uint8)))
    rois = []
    for i in range(6):
        r = ROILayer(f"R{i}", 400, 300)
        r.mask[20 + 10 * i:200 + 10 * i, 20 + 20 * i:250 + 20 * i] = 1
        app.layer_stack.add_roi(r)
        rois.append(r)
    app.canvas.refresh_image()
    app.canvas.setTransform(QTransform.fromScale(1.0, 1.0))
    app.canvas.centerOn(200, 150)
    app.canvas.refresh_overlays()
    app.layer_panel.refresh()
    QApplication.processEvents()
    return app, rois


def test_unticking_during_a_full_refresh_is_not_undone_by_it(six_roi_app):
    app, rois = six_roi_app
    _refresh_with_a_click_midway(app, lambda: _tick(app, 1, False))   # R1, mid-refresh
    item = app.canvas._roi_items[id(rois[1])]
    assert not rois[1].visible and not item.isVisible()
    QApplication.processEvents()                       # the deferred redo
    assert not item.isVisible()
    _tick(app, 1, True)
    assert item.isVisible()


def test_an_edit_to_an_roi_shown_off_screen_appears_when_panned_to(zoomed_out_app):
    """Auto-overlap edits an ROI that was shown while off-screen."""
    app, a, b = zoomed_out_app
    canvas = app.canvas
    app._select_roi_layer(a)
    canvas.setTransform(QTransform.fromScale(4, 4))
    canvas.centerOn(590, 320)                          # B in view, at LOD 0
    canvas.refresh_overlays()
    QApplication.processEvents()
    _tick(app, 1, False)
    canvas.centerOn(60, 60)                            # B out of view
    _tick(app, 1, True)
    b.mask[300:310, 600:610] = 0                       # erased while off-screen
    canvas.refresh_dirty_region(b, (300, 310, 600, 610))
    canvas.centerOn(590, 320)
    _run_viewport_check(canvas)
    item = canvas._roi_items[id(b)]
    assert item.isVisible() and item.scale() == 1
    ox, oy = int(item.pos().x()), int(item.pos().y())
    assert item.image().pixelColor(605 - ox, 305 - oy).alpha() == 0    # the erase
    assert item.image().pixelColor(500 - ox, 200 - oy).alpha() > 0     # the rest


def test_show_after_a_selective_render_at_another_width_matches_full_refresh(zoomed_out_app):
    app, a, b = zoomed_out_app
    canvas = app.canvas
    app.layer_stack.fill_mode = "boundary"
    app._select_roi_layer(a)
    _tick(app, 1, False)
    canvas.setTransform(QTransform.fromScale(0.26, 0.26))
    canvas.refresh_overlays()
    canvas.setTransform(QTransform.fromScale(0.45, 0.45))
    canvas.refresh_active_overlay(a)                   # A alone at the new width
    canvas.setTransform(QTransform.fromScale(0.26, 0.26))
    _tick(app, 1, True)
    after_toggle = _overlay_pixels(app, [a, b])
    canvas.refresh_overlays()
    assert after_toggle == _overlay_pixels(app, [a, b])


def test_hidden_rois_do_not_delay_the_zoom_redraw_of_visible_ones(app):
    from montaris.canvas import ImageCanvas
    n_hidden = ImageCanvas._LOD_BATCH_SIZE            # a whole batch of them
    app.layer_stack.set_image(ImageLayer("img", np.zeros((300, 400), dtype=np.uint8)))
    for i in range(n_hidden + 2):
        r = ROILayer(f"H{i}", 400, 300)
        r.mask[10:290, 10:390] = 1
        app.layer_stack.add_roi(r)
    target = app.layer_stack.roi_layers[-1]
    canvas = app.canvas
    canvas.set_active_layer(app.layer_stack.roi_layers[0])
    canvas.setTransform(QTransform.fromScale(1.0, 1.0))
    canvas.refresh_overlays()
    for r in app.layer_stack.roi_layers[1:1 + n_hidden]:
        r.visible = False
        canvas.refresh_roi_visibility(r)
    canvas.setTransform(QTransform.fromScale(0.2, 0.2))  # LOD 2
    _run_viewport_check(canvas)                        # one batch
    assert canvas._roi_items[id(target)].scale() == 4


def test_show_after_an_edge_tile_at_another_width_matches_full_refresh(zoomed_out_app):
    app, a, b = zoomed_out_app
    canvas = app.canvas
    app.layer_stack.fill_mode = "boundary"
    app._select_roi_layer(a)
    _tick(app, 1, False)
    canvas.setTransform(QTransform.fromScale(0.26, 0.26))   # outline 4 px
    canvas.refresh_overlays()
    canvas.setTransform(QTransform.fromScale(0.45, 0.45))   # same LOD, outline 2 px
    a.mask[200:210, 200:210] = 0                            # a hole well inside A
    canvas.refresh_dirty_region(a, (200, 210, 200, 210))    # edge tile at 2 px
    canvas.setTransform(QTransform.fromScale(0.26, 0.26))
    _tick(app, 1, True)
    after_toggle = _overlay_pixels(app, [a, b])
    canvas.refresh_overlays()
    assert after_toggle == _overlay_pixels(app, [a, b])


def test_unticking_show_all_hides_off_screen_rois_too(zoomed_out_app):
    app, a, b = zoomed_out_app
    canvas = app.canvas
    app._select_roi_layer(a)
    canvas.setTransform(QTransform.fromScale(4, 4))
    canvas.centerOn(590, 320)                          # B in view, drawn
    canvas.refresh_overlays()
    canvas.centerOn(60, 60)                            # B out of view
    app.layer_panel.show_all_cb.setChecked(False)
    QApplication.processEvents()
    assert not b.visible and not canvas._roi_items[id(b)].isVisible()
    canvas.centerOn(590, 320)
    _run_viewport_check(canvas)
    assert not canvas._roi_items[id(b)].isVisible()


@pytest.mark.parametrize("erase_all", [True, False])
def test_overlap_edit_of_a_culled_roi_panned_back_into_view(zoomed_out_app, erase_all):
    """B was culled (off-screen) by a full refresh, keeping its old item; it is
    panned back and edited before the viewport check runs."""
    app, a, b = zoomed_out_app
    canvas = app.canvas
    app._select_roi_layer(a)
    canvas.setTransform(QTransform.fromScale(4, 4))
    canvas.centerOn(590, 320)
    canvas.refresh_overlays()                          # B drawn
    b.mask[300:310, 600:610] = 0                       # an earlier edit, not drawn yet
    canvas.centerOn(60, 60)
    canvas.refresh_overlays()                          # B culled: stale, old item kept
    canvas.centerOn(590, 320)                          # back in view, check not run yet
    if erase_all:
        b.mask[:] = 0
        canvas.refresh_dirty_region(b, (0, 600, 0, 800))
        item = canvas._roi_items.get(id(b))
        assert item is None or not item.isVisible()    # no ghost of the old pixels
    else:
        b.mask[200:210, 500:510] = 0
        canvas.refresh_dirty_region(b, (200, 210, 500, 510))
        item = canvas._roi_items[id(b)]
        ox, oy = int(item.pos().x()), int(item.pos().y())
        assert item.isVisible()
        assert item.image().pixelColor(505 - ox, 205 - oy).alpha() == 0   # this edit
        assert item.image().pixelColor(605 - ox, 305 - oy).alpha() == 0   # the earlier one
        assert item.image().pixelColor(450 - ox, 150 - oy).alpha() > 0    # the rest
    _run_viewport_check(canvas)
    item = canvas._roi_items.get(id(b))
    if erase_all:
        assert item is None or not item.isVisible()
    else:
        assert item.isVisible()


@pytest.mark.parametrize("change", ["hide", "empty"])
def test_viewport_check_drops_the_old_pixels_of_a_culled_roi(zoomed_out_app, change):
    """B is culled with its old item kept, then hidden or emptied without a
    redraw of it; panning back must not show the old pixels."""
    app, a, b = zoomed_out_app
    canvas = app.canvas
    app._select_roi_layer(a)
    canvas.setTransform(QTransform.fromScale(4, 4))
    canvas.centerOn(590, 320)
    canvas.refresh_overlays()                          # B drawn
    canvas.centerOn(60, 60)
    canvas.refresh_overlays()                          # B culled: stale, old item kept
    if change == "hide":
        b.visible = False
    else:
        b.mask[:] = 0
        b.invalidate_bbox()
    canvas.centerOn(590, 320)
    _run_viewport_check(canvas)
    item = canvas._roi_items.get(id(b))
    assert item is None or not item.isVisible()


def test_show_all_ticked_during_a_full_refresh_draws_the_rois(six_roi_app):
    app, rois = six_roi_app
    panel = app.layer_panel
    panel.show_all_cb.setChecked(False)
    QApplication.processEvents()
    for i in range(5):                                 # all but the last shown again
        _tick(app, i, True)
    _refresh_with_a_click_midway(app, lambda: panel.show_all_cb.setChecked(True))
    QApplication.processEvents()                       # the full refresh redone
    last = rois[5]
    item = app.canvas._roi_items.get(id(last))
    assert last.visible and item is not None and item.isVisible()


def test_selecting_a_culled_roi_then_painting_does_not_redraw_it_again(zoomed_out_app):
    app, a, b = zoomed_out_app
    canvas = app.canvas
    app._select_roi_layer(a)
    canvas.setTransform(QTransform.fromScale(4, 4))
    canvas.centerOn(590, 320)
    canvas.refresh_overlays()
    canvas.centerOn(60, 60)
    canvas.refresh_overlays()                          # B culled
    canvas.centerOn(590, 320)                          # back, check not run yet
    calls, spy = _count_renders(app)
    with spy:
        app._select_roi_layer(b)
        QApplication.processEvents()
        canvas._stroke_in_progress = True
        try:
            b.mask[300:304, 600:604] = 0
            canvas.refresh_active_overlay_partial(b, (300, 304, 600, 604))
            canvas._flush_dirty()
        finally:
            canvas._stroke_in_progress = False
    assert calls.count(("B", 0)) == 1, calls          # the selection's render only
    item = canvas._roi_items[id(b)]
    ox, oy = int(item.pos().x()), int(item.pos().y())
    assert item.image().pixelColor(602 - ox, 302 - oy).alpha() == 0   # the stroke shows


def test_show_after_a_worker_drawn_outline_at_another_width_matches_full_refresh(zoomed_out_app):
    """Transform All installs worker results through _apply_roi_rgba_result."""
    from montaris.canvas import _compute_roi_rgba_from_crop
    app, a, b = zoomed_out_app
    canvas = app.canvas
    stack = app.layer_stack
    stack.fill_mode = "boundary"
    app._select_roi_layer(a)
    _tick(app, 1, False)
    canvas.setTransform(QTransform.fromScale(0.26, 0.26))
    canvas.refresh_overlays()
    canvas.setTransform(QTransform.fromScale(0.45, 0.45))   # same LOD, another width
    y1, y2, x1, x2 = a.get_bbox()
    result = _compute_roi_rgba_from_crop(
        a.get_mask_crop((y1, y2, x1, x2)).copy(), a.color,
        int(a.opacity * stack._global_opacity_factor), stack.fill_mode, 0,
        x1 + a.offset_x, y1 + a.offset_y,
        boundary_thickness=canvas._boundary_thickness_px(),
        boundary_color=stack.boundary_color, is_selected=True,
        active_boundary_color=stack.active_boundary_color)
    canvas._apply_roi_rgba_result(a, 0, result)
    canvas.setTransform(QTransform.fromScale(0.26, 0.26))
    _tick(app, 1, True)
    after_toggle = _overlay_pixels(app, [a, b])
    canvas.refresh_overlays()
    assert after_toggle == _overlay_pixels(app, [a, b])


def test_an_overlap_edit_redraws_a_culled_roi_at_the_zoom_level(zoomed_out_app):
    """Panned back into view at LOD 2 before the viewport check: the whole
    redraw is at that LOD, not at full resolution."""
    app, a, b = zoomed_out_app
    canvas = app.canvas
    app._select_roi_layer(a)
    canvas.setTransform(QTransform.fromScale(4, 4))
    canvas.centerOn(590, 320)
    canvas.refresh_overlays()                          # B drawn at LOD 0
    canvas.centerOn(60, 60)
    canvas.refresh_overlays()                          # B culled
    canvas.setTransform(QTransform.fromScale(0.2, 0.2))  # all in view, LOD 2
    assert canvas._current_lod_level() == 2
    b.mask[300:308, 600:608] = 0                       # 4-aligned from B's corner (420, 80)
    canvas.refresh_dirty_region(b, (300, 308, 600, 608))
    item = canvas._roi_items[id(b)]
    assert item.isVisible() and item.scale() == 4
    ox, oy = int(item.pos().x()), int(item.pos().y())
    assert item.image().pixelColor((604 - ox) // 4, (304 - oy) // 4).alpha() == 0


def test_show_all_on_select_off_during_a_full_refresh_leaves_it_hidden(six_roi_app):
    app, rois = six_roi_app
    panel = app.layer_panel
    panel.show_all_cb.setChecked(False)
    QApplication.processEvents()
    for i in range(5):
        _tick(app, i, True)
    last = rois[5]

    def clicks():
        panel.show_all_cb.setChecked(True)
        app._select_roi_layer(last)                    # drawn by the selection pass
        panel.show_all_cb.setChecked(False)

    _refresh_with_a_click_midway(app, clicks)
    QApplication.processEvents()                       # the full refresh redone
    item = app.canvas._roi_items.get(id(last))
    assert not last.visible and (item is None or not item.isVisible())


def test_an_roi_moved_during_a_full_refresh_is_drawn_where_it_now_is(six_roi_app):
    """An ROI marked stale while a full refresh pumps events (Transform All
    marks one whose new place it culls as off-screen; here it is in view, as
    after panning to it) keeps that mark when the refresh installs its older,
    pre-move result, so the viewport check redraws it where it now is."""
    app, rois = six_roi_app
    canvas = app.canvas
    # First batch (>= 4 jobs even with a 2-worker pool), collected after the
    # first pump: the refresh installs its pre-move result for it.
    r = rois[2]

    def move_it():
        r.mask[:] = 0
        r.mask[250:290, 340:390] = 1                   # its new place
        r.invalidate_bbox()
        canvas._roi_stale.add(id(r))                   # stale, as Transform All's cull marks it

    _refresh_with_a_click_midway(app, move_it)
    _run_viewport_check(canvas)
    item = canvas._roi_items[id(r)]
    assert item.isVisible()
    assert (int(item.pos().x()), int(item.pos().y())) == (340, 250)


def test_a_coarse_render_does_not_stop_the_viewport_check_redrawing_it(zoomed_out_app):
    """Transform All renders at LOD >= 2 even at 100 %; a culled ROI it redraws
    must still get its full-detail redraw from the viewport check."""
    app, a, b = zoomed_out_app
    canvas = app.canvas
    app._select_roi_layer(a)
    canvas.setTransform(QTransform.fromScale(1.0, 1.0))
    canvas.centerOn(150, 150)
    canvas.refresh_overlays()
    canvas.centerOn(60, 60)
    canvas.setTransform(QTransform.fromScale(4, 4))
    canvas.refresh_overlays()                          # B culled
    canvas.setTransform(QTransform.fromScale(1.0, 1.0))
    canvas.centerOn(590, 320)                          # B back in view at LOD 0
    canvas._refresh_roi_item(b, app.layer_stack.roi_layers.index(b), lod_level=2)
    _run_viewport_check(canvas)
    assert canvas._roi_items[id(b)].scale() == 1


@pytest.fixture
def wide_app(app):
    """A (left) and B (far right) on a 600 x 4000 image, A active, 100 %
    zoom centred on A, fully refreshed: B is culled off-screen."""
    app.layer_stack.set_image(ImageLayer("img", np.zeros((600, 4000), dtype=np.uint8)))
    a, b = ROILayer("A", 4000, 600), ROILayer("B", 4000, 600)
    a.mask[50:500, 50:380] = 1
    b.mask[80:560, 3500:3800] = 1
    app.layer_stack.add_roi(a)
    app.layer_stack.add_roi(b)
    app.canvas.refresh_image()
    app.layer_panel.refresh()
    app._select_roi_layer(a)
    app.canvas.setTransform(QTransform.fromScale(1.0, 1.0))
    app.canvas.centerOn(200, 300)
    app.canvas.refresh_overlays()
    return app, a, b


def _stop_viewport_timer(canvas):
    """As if the zoom changed again before the debounced check ran."""
    if canvas._lod_timer is not None:
        canvas._lod_timer.stop()


def _active_outline_pixel(item, colour):
    """True when the overlay's first drawn pixel (on its top edge) has ``colour``."""
    img = item.image()
    for y in range(img.height()):
        for x in range(img.width()):
            c = img.pixelColor(x, y)
            if c.alpha() > 0:
                return (c.red(), c.green(), c.blue()) == tuple(colour)
    return False


def test_a_selection_made_during_a_full_refresh_is_not_overwritten_by_it(six_roi_app):
    """The refresh computed R2 unselected at a coarse LOD before the click; its
    result must not replace the selection pass's redraw."""
    app, rois = six_roi_app
    canvas = app.canvas
    canvas.setTransform(QTransform.fromScale(0.3, 0.3))   # LOD 1: inactive ROIs at scale 2
    canvas.centerOn(200, 150)
    app._select_roi_layer(rois[0])
    QApplication.processEvents()
    target = rois[2]                                    # first batch, collected after the pump
    _refresh_with_a_click_midway(app, lambda: app._select_roi_layer(target))
    QApplication.processEvents()
    item = canvas._roi_items[id(target)]
    assert canvas._active_layer is target
    assert item.isVisible() and item.scale() == 1          # was 2: the refresh's older result
    assert _active_outline_pixel(item, app.layer_stack.active_boundary_color)


def test_a_secondary_roi_selected_off_screen_keeps_its_viewport_redraw(wide_app):
    """B, culled off-screen, is added to the selection at a passing zoom of
    another LOD; back at the first zoom and panned to, it is drawn at that LOD."""
    app, a, b = wide_app
    canvas = app.canvas
    vp = lambda: canvas.mapToScene(canvas.viewport().rect()).boundingRect()
    assert canvas._roi_off_screen(b, vp())             # culled
    canvas.setTransform(QTransform.fromScale(0.45, 0.45))  # LOD 1, B still off-screen
    canvas.centerOn(200, 300)
    assert canvas._roi_off_screen(b, vp())
    canvas._selection.set([a, b])                       # B drawn now, at LOD 1 (scale 2)
    _stop_viewport_timer(canvas)                        # zoomed back before the check ran
    QApplication.processEvents()
    assert canvas._active_layer is a
    canvas.setTransform(QTransform.fromScale(1.0, 1.0))
    canvas.centerOn(3650, 300)
    _run_viewport_check(canvas)
    assert canvas._roi_items[id(b)].scale() == 1


def test_an_roi_deleted_during_a_full_refresh_leaves_no_pixels(six_roi_app):
    app, rois = six_roi_app
    target = rois[2]                                   # first batch, collected after the pump
    app._select_roi_layer(target)
    QApplication.processEvents()
    _refresh_with_a_click_midway(app, app.clear_active_roi)   # Delete (no confirmation)
    assert target not in app.layer_stack.roi_layers
    QApplication.processEvents()                       # the full refresh redone
    item = app.canvas._roi_items.get(id(target))
    assert item is None or not item.isVisible()


def test_an_opacity_change_during_a_full_refresh_is_drawn(six_roi_app):
    app, rois = six_roi_app
    target = rois[2]

    def make_it_transparent():
        target.opacity = 0
        app.canvas.refresh_overlays_lut_only()         # as the opacity slider does

    _refresh_with_a_click_midway(app, make_it_transparent)
    QApplication.processEvents()                       # the full refresh redone
    item = app.canvas._roi_items[id(target)]
    ox, oy = int(item.pos().x()), int(item.pos().y())
    sx = int(item.scale())
    assert item.image().pixelColor((150 - ox) // sx, (100 - oy) // sx).alpha() == 0


def test_promoting_then_demoting_a_culled_roi_at_a_passing_zoom(wide_app):
    """B, culled off-screen, is made active then inactive again at a zoom of
    another LOD; back at the first zoom and panned to, it is drawn at that LOD."""
    app, a, b = wide_app
    canvas = app.canvas                                # B culled at LOD 0 (wide_app)
    canvas.setTransform(QTransform.fromScale(0.45, 0.45))  # LOD 1
    canvas.centerOn(200, 300)
    canvas._selection.set([b])                          # B active: drawn at LOD 0
    canvas._selection.set([a])                          # B inactive again: drawn at LOD 1
    _stop_viewport_timer(canvas)                        # zoomed back before the check ran
    assert canvas._roi_items[id(b)].scale() == 2
    canvas.setTransform(QTransform.fromScale(1.0, 1.0))
    canvas.centerOn(3650, 300)
    _run_viewport_check(canvas)
    assert canvas._roi_items[id(b)].scale() == 1


def test_showing_an_roi_at_a_passing_zoom_gets_redrawn_at_the_settled_one(zoomed_out_app):
    app, a, b = zoomed_out_app
    canvas = app.canvas
    app._select_roi_layer(a)
    canvas.setTransform(QTransform.fromScale(0.55, 0.55))   # LOD 0
    canvas.refresh_overlays()
    _tick(app, 1, False)
    canvas.setTransform(QTransform.fromScale(0.44, 0.44))   # LOD 1 in passing
    _stop_viewport_timer(canvas)
    _tick(app, 1, True)                                # drawn at LOD 1
    _stop_viewport_timer(canvas)
    assert canvas._roi_items[id(b)].scale() == 2
    canvas.setTransform(QTransform.fromScale(0.55, 0.55))   # back before the check ran
    _run_viewport_check(canvas)
    assert canvas._roi_items[id(b)].scale() == 1


def test_an_edit_at_a_passing_zoom_gets_redrawn_at_the_settled_one(zoomed_out_app):
    app, a, b = zoomed_out_app
    canvas = app.canvas
    app._select_roi_layer(a)
    canvas.setTransform(QTransform.fromScale(4, 4))
    canvas.centerOn(590, 320)
    canvas.refresh_overlays()                          # B drawn, LOD 0
    canvas.centerOn(60, 60)
    canvas.refresh_overlays()                          # B culled
    canvas.setTransform(QTransform.fromScale(0.44, 0.44))   # LOD 1 in passing, B in view
    _stop_viewport_timer(canvas)
    b.mask[300:304, 600:604] = 0
    canvas.refresh_dirty_region(b, (300, 304, 600, 604))    # B drawn whole at LOD 1
    assert canvas._roi_items[id(b)].scale() == 2
    canvas.setTransform(QTransform.fromScale(0.55, 0.55))   # back to LOD 0
    _run_viewport_check(canvas)
    assert canvas._roi_items[id(b)].scale() == 1


@pytest.mark.parametrize("during_the_pump", ["nothing", "notify", "zoom"])
def test_a_full_refresh_with_nothing_to_redo_runs_once(six_roi_app, during_the_pump):
    """A selection made silently just before it (as Transform All / Move All
    do), its notification possibly arriving while the refresh pumps events,
    or the view zoomed meanwhile (redrawing for a zoom is the viewport
    check's job): nothing needs the full refresh run again, so it runs once."""
    from PySide6.QtCore import QTimer
    from montaris.canvas import ImageCanvas
    app, rois = six_roi_app
    canvas = app.canvas
    # What Move All's select-all does (tools/move.py), then the refresh
    canvas._selection.select_all_silent(app.layer_stack.roi_layers)
    canvas._active_layer = app.layer_stack.roi_layers[0]
    if during_the_pump == "notify":
        QTimer.singleShot(0, lambda: canvas._selection.changed.emit(
            canvas._selection._layers))
    midway = {
        "nothing": lambda: None,
        "notify": QApplication.processEvents,          # delivers the queued notification
        "zoom": lambda: canvas.setTransform(QTransform.fromScale(0.3, 0.3)),  # LOD 1
    }[during_the_pump]
    runs = []
    real = ImageCanvas._do_refresh_overlays

    def counting(self):
        runs.append(1)
        return real(self)

    with patch.object(ImageCanvas, "_do_refresh_overlays", counting):
        _refresh_with_a_click_midway(app, midway)      # asserts the pumping path ran
        QApplication.processEvents()                   # a replay would run here
    assert len(runs) == 1


def test_a_zoom_during_a_full_refresh_is_redrawn_after_it(six_roi_app):
    """The debounced viewport check fires while the refresh pumps events: it
    must wait, or the refresh's later results (at the old LOD) stick."""
    app, rois = six_roi_app
    canvas = app.canvas

    def zoom_and_check():
        canvas.setTransform(QTransform.fromScale(0.3, 0.3))   # LOD 0 -> 1
        _run_viewport_check(canvas)                    # the timer firing mid-pump

    _refresh_with_a_click_midway(app, zoom_and_check)
    QApplication.processEvents()
    _run_viewport_check(canvas)
    for r in rois:
        if r is not canvas._active_layer:
            assert canvas._roi_items[id(r)].scale() == 2, r.name
