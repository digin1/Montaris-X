"""Multi-channel TIFFs open as an ImageJ-style colour composite (GitLab #1).

A 2-channel ImageJ hyperstack (axes 'CYX') used to be read as a 2-slice
z-stack, so the channels sat on a Z slider and showed one at a time in grey.
These tests pin the fixed behaviour:
  - a 'CYX' TIFF is channels, not Z, and each channel keeps its ImageJ colour
    and saved display range;
  - opening one shows its channels (only those) merged in their colours;
  - 16-bit channels are as bright in the composite as in the single view;
  - each channel keeps its own brightness/contrast in the composite;
  - switching the active montage or grid cell, opening another file, or
    scrubbing Z keeps the merge consistent.
"""
from __future__ import annotations

import time
from unittest.mock import PropertyMock, patch

import numpy as np
import pytest
import tifffile
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog

from montaris.core.display_modes import DisplayCompositor, DisplayMode
from montaris.io.image_io import load_image_stack, probe_tiff

H, W = 40, 60
GREEN = (0, 255, 0)
RED = (255, 0, 0)


def _lut(rgb):
    ramp = np.arange(256, dtype=np.uint16)
    return np.stack([(ramp * c // 255).astype(np.uint8) for c in rgb])


def _write_imagej_channels(path, colors, ranges=None, luts=None, h=H, w=W):
    """Dim 16-bit channels (100, max 3000 of 65535); channel i is bright in band i."""
    n = len(colors)
    data = np.full((n, h, w), 100, dtype=np.uint16)
    band = w // n
    for i in range(n):
        data[i, :, i * band:(i + 1) * band] = 3000
    metadata = {'axes': 'CYX', 'mode': 'composite',
                'LUTs': luts if luts is not None else [_lut(c) for c in colors]}
    if ranges is not None:
        metadata['Ranges'] = ranges
    tifffile.imwrite(str(path), data, imagej=True, metadata=metadata)
    return data


def _open(app, paths, z_result=None, expect_warning=False):
    """Open ``paths`` (one path or a list) through the real app with every
    modal dialog neutralised.

    ``z_result`` answers the z-stack dialog: one tuple for every z-stack, or a
    list of tuples, one per z-stack in the order asked.

    The z-stack dialog is replaced (building it offscreen can crash); the
    large-image downsample prompt answers 1x; an error or an unexpected
    warning box fails the test instead of hanging it; the user's real
    "last folder" setting is left alone. Flip/rotate-on-load are switched
    off for the load and put back afterwards (closing the window saves them
    to the user's real settings). Returns the z-dialog mock.
    """
    flip0 = app._flip_on_load_act.isChecked()
    rot0 = app._rotate_on_load_act.isChecked()
    app._flip_on_load_act.setChecked(False)
    app._rotate_on_load_act.setChecked(False)
    try:
        with patch("montaris.app.ZStackImportDialog") as z_dialog, \
                patch.object(app, "_update_last_dir"), \
                patch("montaris.app.QInputDialog.getItem", return_value=("1x (Original)", True)), \
                patch("montaris.app.QMessageBox.critical",
                      side_effect=AssertionError("load failed")), \
                patch("montaris.app.QMessageBox.warning",
                      side_effect=None if expect_warning else AssertionError("unexpected warning")) as warn:
            if z_result is None:
                z_dialog.return_value.exec.return_value = QDialog.Rejected
            else:
                z_dialog.return_value.exec.return_value = QDialog.Accepted
                if isinstance(z_result, list):
                    type(z_dialog.return_value).result_tuple = PropertyMock(side_effect=z_result)
                else:
                    z_dialog.return_value.result_tuple = z_result
            if not isinstance(paths, (list, tuple)):
                paths = [paths]
            app.open_image([str(p) for p in paths])
        if expect_warning:
            assert warn.called, "expected a warning box"
    finally:
        app._flip_on_load_act.setChecked(flip0)
        app._rotate_on_load_act.setChecked(rot0)
    QApplication.processEvents()
    return z_dialog


def _wait_until(cond, timeout_ms=5000):
    """Process events until ``cond()`` is true (or the deadline passes)."""
    deadline = time.monotonic() + timeout_ms / 1000
    while not cond() and time.monotonic() < deadline:
        QTest.qWait(20)
    return cond()


def _pixel(app, x, y):
    """Colour of the full image (not a slider preview) at image pixel (x, y)."""
    c = app.canvas._image_item.pixmap().toImage().pixelColor(x, y)
    return c.red(), c.green(), c.blue()


@pytest.fixture
def opened_two_channel(app, tmp_path):
    path = tmp_path / "GIJ_two.tif"
    _write_imagej_channels(path, [GREEN, RED])
    z_dialog = _open(app, path)
    assert not z_dialog.called, "a 2-channel image must not ask for z-stack import"
    return app


# ── Reading the file ───────────────────────────────────────────────────

def test_imagej_cyx_tiff_reads_as_colour_channels(tmp_path):
    from montaris.io.image_io import tiff_channel_display
    two = tmp_path / "two.tif"
    _write_imagej_channels(two, [GREEN, RED], ranges=(100.0, 1100.0, 0.0, 3000.0))
    probe = probe_tiff(two)
    assert probe['is_zstack'] is False
    assert probe['n_channels'] == 2
    assert [name for name, _ in load_image_stack(two)] == ["two_ch0", "two_ch1"]
    assert tiff_channel_display(two) == [
        {'color': GREEN, 'range': (100.0, 1100.0)},
        {'color': RED, 'range': (0.0, 3000.0)},
    ]

    # Three fluorescence channels must not be mistaken for one RGB image.
    three = tmp_path / "three.tif"
    data = _write_imagej_channels(three, [RED, GREEN, (0, 0, 255)])
    stack = load_image_stack(three)
    assert len(stack) == 3
    for i, (_name, arr) in enumerate(stack):
        assert arr.shape == (H, W)
        np.testing.assert_array_equal(arr, data[i])


def test_a_single_saved_lut_still_gives_a_composite(app, tmp_path):
    from montaris.io.image_io import tiff_channel_display
    path = tmp_path / "one_lut.tif"
    _write_imagej_channels(path, [GREEN, RED], ranges=(100.0, 1100.0, 0.0, 3000.0),
                           luts=[_lut(GREEN)])
    assert tiff_channel_display(path) == [
        {'color': GREEN, 'range': (100.0, 1100.0)},
        {'color': None, 'range': (0.0, 3000.0)},
    ]
    _open(app, path)
    assert app.display_panel.composite_cb.isChecked()


def test_tcyx_keeps_channels_and_puts_time_on_the_slider(tmp_path):
    from montaris.io.image_io import load_volume_channels
    path = tmp_path / "tcyx.tif"
    data = np.zeros((3, 2, H, W), dtype=np.uint16)          # T=3, C=2
    for t in range(3):
        for c in range(2):
            data[t, c] = 10 * t + c
    tifffile.imwrite(str(path), data, imagej=True, metadata={'axes': 'TCYX'})
    probe = probe_tiff(path)
    assert probe['is_zstack'] and probe['n_slices'] == 3 and probe['n_channels'] == 2
    chans = load_volume_channels(path)
    assert [s for s, _ in chans] == ['_C0', '_C1']
    for c, (_s, vol) in enumerate(chans):
        assert vol.shape == (3, H, W)
        assert [int(vol[t, 0, 0]) for t in range(3)] == [c, 10 + c, 20 + c]


# ── Scaling and compositing ────────────────────────────────────────────

def test_uint16_channel_is_equally_bright_in_composite_and_single_view():
    from montaris.core.display_modes import to_display_uint8
    # Hand-worked: min 0, max 2000 -> 0, 1000*255/2000 = 127.5 -> 127, 255.
    data = np.array([[0, 1000, 2000]], dtype=np.uint16)
    np.testing.assert_array_equal(to_display_uint8(data), [[0, 127, 255]])
    # With an ImageJ range of 1000..2000: 0 clips to 0, 1000 -> 0, 2000 -> 255.
    np.testing.assert_array_equal(to_display_uint8(data, (1000.0, 2000.0)), [[0, 0, 255]])
    # The top of a range is always full white (float32 maths gives 254.99...).
    top = np.array([[107]], dtype=np.uint16)
    np.testing.assert_array_equal(to_display_uint8(top, (100.0, 107.0)), [[255]])
    floats = np.array([[100, 107, 108]], dtype=np.float32)
    np.testing.assert_array_equal(to_display_uint8(floats, (100.0, 107.0)), [[0, 255, 255]])

    comp = DisplayCompositor()
    comp.set_lut(0, (1.0, 1.0, 1.0))
    out = comp.compose([to_display_uint8(data)], DisplayMode.FALSE_COLOR)
    np.testing.assert_array_equal(out[0, :, 0], [0, 127, 255])
    np.testing.assert_array_equal(out[0, :, 1], [0, 127, 255])


def test_row_block_compose_on_pool_matches_reference(monkeypatch):
    from montaris.core import display_modes
    monkeypatch.setattr(display_modes, "_PARALLEL_MIN_PIXELS", 1)
    monkeypatch.setattr(display_modes, "_ROW_BLOCK", 7)   # 40 rows -> 6 blocks, last one partial
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (40, 33), dtype=np.uint8)
    b = rng.integers(0, 256, (40, 33), dtype=np.uint8)
    comp = DisplayCompositor()
    comp.set_lut(0, (1.0, 1.0, 0.0))
    comp.set_lut(1, (1.0, 0.0, 1.0))
    out = comp.compose([a, b], DisplayMode.FALSE_COLOR)
    np.testing.assert_array_equal(out[..., 0], np.minimum(a.astype(int) + b, 255))
    np.testing.assert_array_equal(out[..., 1], a)
    np.testing.assert_array_equal(out[..., 2], b)


def test_layer_display_cache_follows_the_data_array():
    from montaris.core.display_modes import layer_display_uint8
    from montaris.layers import ImageLayer
    layer = ImageLayer("ch", np.array([[0, 1000]], dtype=np.uint16))
    first = layer_display_uint8(layer)
    assert layer_display_uint8(layer) is first                  # cached
    layer.data = np.array([[1000, 0]], dtype=np.uint16)         # what the Z slider does
    np.testing.assert_array_equal(layer_display_uint8(layer), [[255, 0]])


def test_single_view_keeps_only_the_active_channels_display_copy(app, tmp_path):
    for name in ("a.tif", "b.tif"):
        plane = np.zeros((H, W), dtype=np.uint16)
        plane[0, 0] = 1000
        tifffile.imwrite(str(tmp_path / name), plane)
        _open(app, tmp_path / name)
    assert not app.display_panel.composite_cb.isChecked()
    assert app._documents[0].image_layer._display_u8_cache is None
    active = app._documents[1].image_layer
    assert active._display_u8_cache is not None
    # One copy, shared by the canvas and the Smart Auto source.
    assert app.adjustments_panel._image_data is app.canvas._get_display_uint8()


# ── Opening in the app ─────────────────────────────────────────────────

def test_opening_two_channel_tiff_shows_both_channels_in_colour(opened_two_channel):
    app = opened_two_channel
    assert [d.tint_color for d in app._documents] == [GREEN, RED]
    assert app.display_panel.composite_cb.isChecked()
    # Channel 0 is bright in the left half, channel 1 in the right half.
    left = _pixel(app, 5, H // 2)
    right = _pixel(app, W - 5, H // 2)
    assert left[1] == 255 and left[0] < 20 and left[2] == 0, left
    assert right[0] == 255 and right[1] < 20 and right[2] == 0, right
    # The minimap shows the merged colours too.
    mini = app.minimap._image_data
    assert mini.ndim == 3 and tuple(mini[H // 2, 5]) == left


def test_only_the_files_own_channels_are_merged(app, tmp_path):
    plain = tmp_path / "plain.tif"
    plane = np.full((H, W), 3000, dtype=np.uint16)
    plane[0, 0] = 0                                     # min..max 0..3000: shows white
    tifffile.imwrite(str(plain), plane)
    _open(app, plain)                                   # doc 0, bright everywhere
    two = tmp_path / "two.tif"
    _write_imagej_channels(two, [GREEN, RED])
    _open(app, two)                                     # docs 1 and 2
    assert app.display_panel.composite_cb.isChecked()
    assert app.display_panel.get_active_channels() == [1, 2]
    # With the plain image merged in (red, palette slot 0) the green half
    # would turn yellow.
    assert _pixel(app, 5, H // 2) == (0, 255, 0)


def test_imagej_display_range_sets_the_brightness(app, tmp_path):
    path = tmp_path / "ranged.tif"
    # ch0 range 100..6000: its 3000 band shows at (3000-100)*255/5900 = 125.
    _write_imagej_channels(path, [GREEN, RED], ranges=(100.0, 6000.0, 100.0, 3000.0))
    _open(app, path)
    assert app._documents[0].image_layer.display_range == (100.0, 6000.0)
    assert _pixel(app, 5, H // 2) == (0, 125, 0)
    assert _pixel(app, W - 5, H // 2) == (255, 0, 0)


def test_smart_auto_measures_the_displayed_range(app, tmp_path):
    from montaris.core.adjustments import ImageAdjustments
    path = tmp_path / "ranged.tif"
    raw = _write_imagej_channels(path, [GREEN, RED], ranges=(100.0, 6000.0, 100.0, 3000.0))
    _open(app, path)
    app._doc_combo.setCurrentIndex(0)                       # ch0: range 100..6000
    QApplication.processEvents()
    app.adjustments_panel._adj_btns[0].click()              # Smart Auto
    shown = np.where(raw[0] == 3000, 125, 0).astype(np.uint8)   # hand-worked, as above
    want = ImageAdjustments.smart_auto(shown)
    got = app._adjustments
    assert (got._window_min, got._window_max) == (want._window_min, want._window_max)


def _write_zcyx(path):
    """4 planes x 2 channels; every plane holds its own value, channel 1 adds 100."""
    data = np.zeros((4, 2, H, W), dtype=np.uint16)
    for z in range(4):
        data[z, 0] = 1000 + z
        data[z, 1] = 1100 + z
        data[z, :, 0, 0] = 0                                # keep min..max non-trivial
        data[z, :, 0, 1] = 4000 * (z + 1)                   # max differs per plane
    tifffile.imwrite(str(path), data, imagej=True,
                     metadata={'axes': 'ZCYX', 'mode': 'composite',
                               'LUTs': [_lut(GREEN), _lut(RED)]})
    return data


def test_zstack_channels_get_colours_and_scrub_together(app, tmp_path):
    path = tmp_path / "zc.tif"
    _write_zcyx(path)
    _open(app, path, z_result=('slice', 1, False))
    docs = app._documents
    assert [d.tint_color for d in docs] == [GREEN, RED]
    assert app.display_panel.composite_cb.isChecked()
    # The slider starts on the imported plane, and both channels show it.
    assert app._z_slider.value() == 1
    assert [int(d.image_layer.data[5, 5]) for d in docs] == [1001, 1101]
    app._z_slider.setValue(3)
    QApplication.processEvents()
    assert [int(d.image_layer.data[5, 5]) for d in docs] == [1003, 1103]
    # Smart Auto / Quick Boost now measure the new plane: ch1 (active) at
    # plane 3 shows 1103 * 255 / 16000 = 17.6 -> 17 (plane 1 would give 35).
    assert app._active_doc_index == 1
    assert int(app.adjustments_panel._image_data[5, 5]) == 17


def test_switching_montage_keeps_the_composite(opened_two_channel):
    app = opened_two_channel
    app._doc_combo.setCurrentIndex(0)
    QApplication.processEvents()
    assert app._active_doc_index == 0
    assert app.display_panel.composite_cb.isChecked()
    assert _pixel(app, 5, H // 2)[1] == 255      # green half still green
    assert _pixel(app, W - 5, H // 2)[0] == 255  # red half still red


def test_switching_channel_keeps_each_channels_brightness(opened_two_channel):
    app = opened_two_channel                     # active doc = ch1 (red)
    app._adjustments.brightness = -0.5
    app.canvas._adjustments = app._adjustments
    app._apply_adjustments()
    before = (_pixel(app, 5, H // 2), _pixel(app, W - 5, H // 2))
    assert before[0][1] == 255                   # ch0 (green) untouched
    assert before[1][0] < 255                    # ch1 (red) darkened
    app._doc_combo.setCurrentIndex(0)
    QApplication.processEvents()
    assert (_pixel(app, 5, H // 2), _pixel(app, W - 5, H // 2)) == before


def test_switching_montage_and_back_keeps_the_brightness_set_on_the_slider(app, tmp_path):
    """GitLab #3: Composite View over separate single-channel montage files.
    Brightness set on one with the slider; switching to the other montage and
    back must leave the merged image as it was, while the slider follows the
    active montage (on 467c577 the merge changed on every switch)."""
    paths = []
    for i in range(2):
        data = np.full((H, W), 100, dtype=np.uint16)
        data[:, i * (W // 2):(i + 1) * (W // 2)] = 3000          # bright in its own half
        data[0, 0] = 0                                           # keep min..max non-trivial
        path = tmp_path / f"section_ch{i}.tif"
        tifffile.imwrite(str(path), data)
        paths.append(path)
    _open(app, paths)
    app.display_panel.composite_cb.setChecked(True)
    QApplication.processEvents()
    assert app._composite_mode and len(app._documents) == 2
    active = app._active_doc_index
    other = 1 - active
    slider = app.adjustments_panel.brightness_slider

    def merged():
        return [_pixel(app, x, H // 2) for x in (5, W // 2 - 5, W // 2 + 5, W - 5)]

    before = merged()
    slider.setValue(-60)                                         # as the user drags it
    app._apply_adjustments()                                     # the slider's debounce, now
    adjusted = merged()
    assert adjusted != before                                    # the slider took effect
    app._doc_combo.setCurrentIndex(other)
    QApplication.processEvents()
    assert slider.value() == 0                                   # the other montage's own setting
    assert merged() == adjusted
    app._doc_combo.setCurrentIndex(active)
    QApplication.processEvents()
    assert slider.value() == -60
    assert merged() == adjusted


def test_switching_channel_keeps_a_windowed_channel(app, tmp_path):
    from montaris.core.adjustments import ImageAdjustments
    path = tmp_path / "ranged.tif"
    _write_imagej_channels(path, [GREEN, RED], ranges=(100.0, 6000.0, 100.0, 3000.0))
    _open(app, path)
    app._doc_combo.setCurrentIndex(0)                 # ch0 (green); band shows at 125
    QApplication.processEvents()
    app._adjustments = ImageAdjustments(_window_min=0.0, _window_max=0.5)   # Smart-Auto style
    app.canvas._adjustments = app._adjustments
    app._apply_adjustments()
    windowed = _pixel(app, 5, H // 2)
    assert windowed[1] > 200, windowed                # 125/255 / 0.5 -> ~250
    app._doc_combo.setCurrentIndex(1)                 # ch1 active
    QApplication.processEvents()
    assert _pixel(app, 5, H // 2) == windowed         # ch0 keeps its window


def test_opening_a_plain_image_while_composite_is_on_keeps_the_merge(opened_two_channel, tmp_path):
    app = opened_two_channel                            # active doc = ch1 (red)
    app._adjustments.brightness = -0.5                  # darken ch1 first
    app.canvas._adjustments = app._adjustments
    app._apply_adjustments()
    third = tmp_path / "third.tif"
    plane = np.full((H, W), 100, dtype=np.uint16)
    plane[:, :10] = 3000
    tifffile.imwrite(str(third), plane)
    _open(app, third)
    assert len(app._documents) == 3
    assert app.display_panel.composite_cb.isChecked()
    assert app._adjustments.is_identity()               # the new channel starts neutral
    assert 0 < _pixel(app, W - 5, H // 2)[0] < 255      # ch1 keeps its darkening
    # ch0 green + the untinted third doc, undimmed, in its default colour (blue).
    assert _pixel(app, 5, H // 2) == (0, 255, 255)


def test_channels_skipped_for_size_do_not_switch_composite_on(app, tmp_path):
    for name in ("a.tif", "b.tif"):
        tifffile.imwrite(str(tmp_path / name), np.zeros((30, 30), dtype=np.uint16))
        _open(app, tmp_path / name)
    two = tmp_path / "two.tif"
    _write_imagej_channels(two, [GREEN, RED])           # 40 x 60: wrong size
    _open(app, two, expect_warning=True)
    assert len(app._documents) == 2
    assert not app.display_panel.composite_cb.isChecked()


def test_grid_cell_keeps_its_composite(app, tmp_path):
    grid = app._canvas_grid
    grid.setup_grid(1, 2)
    QApplication.processEvents()
    path = tmp_path / "two.tif"
    _write_imagej_channels(path, [GREEN, RED])
    _open(app, path)                                    # into cell (0, 0)
    assert app.display_panel.composite_cb.isChecked()
    grid._set_active(grid.cell_at(0, 1))
    QApplication.processEvents()
    assert not app.display_panel.composite_cb.isChecked()   # the empty cell
    left = grid.cell_at(0, 0).canvas._image_item.pixmap().toImage().pixelColor(5, H // 2)
    assert (left.red(), left.green()) == (0, 255)           # still merged while inactive
    grid._set_active(grid.cell_at(0, 0))
    QApplication.processEvents()
    assert app.display_panel.composite_cb.isChecked()
    assert app.display_panel.get_active_channels() == [0, 1]
    assert _pixel(app, 5, H // 2) == (0, 255, 0)
    assert _pixel(app, W - 5, H // 2) == (255, 0, 0)


# ── Large images: slider preview ───────────────────────────────────────

LH, LW = 2100, 2000   # 4.2 MP per channel: above the 4 MP preview threshold


@pytest.fixture
def opened_large(app, tmp_path):
    path = tmp_path / "large.tif"
    _write_imagej_channels(path, [GREEN, RED], h=LH, w=LW)
    _open(app, path)
    assert app.display_panel.composite_cb.isChecked()
    return app


def test_large_image_slider_previews_the_view_then_redraws_all(opened_large):
    app = opened_large
    app._adjustments.brightness = -0.5
    app.canvas._adjustments = app._adjustments
    app._apply_adjustments()
    preview = app.canvas._image_preview_item
    assert preview is not None                            # previewed on top
    assert preview.pixmap().width() < LW                  # at about screen resolution
    assert app.canvas._image_item.pixmap().width() == LW  # full image kept underneath
    assert app._full_composite_timer.isActive()           # whole redraw scheduled
    assert _wait_until(lambda: app.canvas._image_preview_item is None)
    assert 0 < _pixel(app, LW - 5, LH // 2)[0] < 255      # ch1 (active) darkened
    assert _pixel(app, 5, LH // 2)[1] == 255              # ch0 untouched


def test_pending_single_view_redraw_does_not_cover_the_composite(opened_large):
    app = opened_large
    app.display_panel.composite_cb.setChecked(False)      # single view
    app._adjustments.brightness = -0.5
    app.canvas._adjustments = app._adjustments
    app._apply_adjustments()                              # schedules a full single-view redraw
    app.display_panel.composite_cb.setChecked(True)       # before it fires
    assert _wait_until(lambda: not app.canvas._full_adj_timer.isActive())
    QApplication.processEvents()
    assert _pixel(app, 5, LH // 2)[1] == 255              # green half still merged in
    assert _pixel(app, LW - 5, LH // 2)[0] > 0


def test_large_image_out_of_view_gets_no_preview(opened_large):
    from PySide6.QtGui import QTransform
    app = opened_large
    app.canvas.setTransform(QTransform.fromScale(10, 10))
    app.canvas.centerOn(-250, -250)                       # in the scene margin, no image in view
    app._adjustments.brightness = -0.5
    app.canvas._adjustments = app._adjustments
    app._apply_adjustments()
    assert app.canvas._image_preview_item is None
    assert _pixel(app, LW - 5, LH // 2)[0] == 255         # nothing redrawn while out of view
    assert app._full_composite_timer.isActive()
    assert _wait_until(lambda: not app._full_composite_timer.isActive())
    QApplication.processEvents()
    assert 0 < _pixel(app, LW - 5, LH // 2)[0] < 255      # whole image redrawn at rest


# ── Round-3 review fixes ───────────────────────────────────────────────

def test_no_ticked_channel_shows_black(opened_two_channel):
    app = opened_two_channel
    for cb in app.display_panel._channel_checkboxes:
        cb.setChecked(False)
    QApplication.processEvents()
    assert app.display_panel.composite_cb.isChecked()
    assert _pixel(app, 5, H // 2) == (0, 0, 0)
    assert _pixel(app, W - 5, H // 2) == (0, 0, 0)


def test_auto_composite_uses_the_files_colours_whatever_the_mode(app, tmp_path):
    combo = app.display_panel.mode_combo
    combo.setCurrentIndex(combo.findData(DisplayMode.FIRST_CHANNEL))
    path = tmp_path / "two.tif"
    _write_imagej_channels(path, [GREEN, RED])
    _open(app, path)
    assert combo.currentData() == DisplayMode.FALSE_COLOR
    assert _pixel(app, 5, H // 2) == (0, 255, 0)
    assert _pixel(app, W - 5, H // 2) == (255, 0, 0)


def test_folder_detectors_see_the_last_loaded_image(app, tmp_path):
    two = tmp_path / "two.tif"
    _write_imagej_channels(two, [GREEN, RED])
    plain = tmp_path / "plain.tif"
    tifffile.imwrite(str(plain), np.zeros((H, W), dtype=np.uint16))
    seen = []
    with patch.object(app, "_auto_detect_session",
                      side_effect=lambda folder: seen.append(app._active_doc_index)):
        _open(app, [two, plain])
    assert seen == [2]                       # the plain image, loaded last, as before
    assert app._active_doc_index == 1        # then a merged channel becomes active


@pytest.fixture
def untransformed_loads(app):
    """Flip/Rotate-on-load off for direct loads; put back before close() saves them."""
    actions = (app._flip_on_load_act, app._rotate_on_load_act)
    states = [a.isChecked() for a in actions]
    for a in actions:
        a.setChecked(False)
    yield
    for a, state in zip(actions, states):
        a.setChecked(state)


def test_each_channel_keeps_its_own_downsample_factor(app, untransformed_loads):
    from montaris.layers import ImageLayer
    app.layer_stack.set_image(ImageLayer("base", np.zeros((H, W), dtype=np.uint16)))
    app.canvas.refresh_image()
    vol = np.zeros((3, 2 * H, 2 * W), dtype=np.uint16)
    for z in range(3):
        vol[z] = z + 1
    app._load_single_channel("base", app.layer_stack.image_layer.data, 1, [])
    app._load_single_channel("c0", vol[0], 2, [], volume_data=vol, z_sync_group=7)
    app._load_single_channel("c1", vol[0], 2, [], volume_data=vol, z_sync_group=7)
    assert [d.downsample_factor for d in app._documents[-3:]] == [1, 2, 2]
    app._z_slider.setValue(2)
    QApplication.processEvents()
    assert [d.image_layer.data.shape for d in app._documents[-2:]] == [(H, W), (H, W)]


def test_a_skipped_file_does_not_hand_its_z_group_to_the_next(app, tmp_path):
    tifffile.imwrite(str(tmp_path / "base.tif"), np.zeros((H, W), dtype=np.uint16))
    _open(app, tmp_path / "base.tif")
    wrong = tmp_path / "wrong.tif"
    tifffile.imwrite(str(wrong), np.zeros((3, 10, 10), dtype=np.uint16), imagej=True,
                     metadata={'axes': 'ZYX'})
    stack = tmp_path / "zc.tif"
    _write_zcyx(stack)                                   # 4 planes x 2 channels
    single = tmp_path / "zs.tif"
    tifffile.imwrite(str(single), np.zeros((2, H, W), dtype=np.uint16), imagej=True,
                     metadata={'axes': 'ZYX'})
    answers = [('synced', 0, False), ('slice', 2, False), ('synced', 0, False)]
    _open(app, [wrong, stack, single], z_result=answers, expect_warning=True)
    groups = [d.z_sync_group for d in app._documents[1:]]
    assert len(groups) == 3 and groups[0] == groups[1] != groups[2]


def _write_zc_means(path):
    """2 planes x 2 channels. ch0: plane 0 all bright, plane 1 in thirds
    (4000 / 2000 / 200 -> 255 / 127 / 12); ch1 constant (shows black)."""
    data = np.zeros((2, 2, H, W), dtype=np.uint16)          # Z, C, Y, X
    data[0, 0] = 1000
    data[1, 0, :, : W // 3] = 4000
    data[1, 0, :, W // 3: 2 * W // 3] = 2000
    data[1, 0, :, 2 * W // 3:] = 200
    data[:, 0, 0, 0] = 0
    data[:, 1] = 500
    tifffile.imwrite(str(path), data, imagej=True,
                     metadata={'axes': 'ZCYX', 'mode': 'composite',
                               'LUTs': [_lut(GREEN), _lut(RED)]})


def test_selecting_a_channel_after_z_scrub_keeps_its_contrast(app, tmp_path):
    path = tmp_path / "zc_means.tif"
    _write_zc_means(path)
    _open(app, path, z_result=('slice', 0, False))
    app._doc_combo.setCurrentIndex(0)
    QApplication.processEvents()
    app._adjustments.contrast = 0.5
    app.canvas._adjustments = app._adjustments
    app._apply_adjustments()
    app._doc_combo.setCurrentIndex(1)
    QApplication.processEvents()
    app._z_slider.setValue(1)
    QApplication.processEvents()
    # ch0's middle third is mid-grey on plane 1; with a pivot measured on
    # plane 0 (all bright) contrast would push it to black.
    shown = _pixel(app, W // 2, H // 2)[1]
    assert shown > 60, shown
    app._doc_combo.setCurrentIndex(0)
    QApplication.processEvents()
    assert _pixel(app, W // 2, H // 2)[1] == shown
    app._refresh_composite()                                # any later redraw
    assert _pixel(app, W // 2, H // 2)[1] == shown


def test_single_view_after_z_scrub_keeps_a_channels_contrast(app, tmp_path):
    path = tmp_path / "zc_means.tif"
    _write_zc_means(path)
    _open(app, path, z_result=('slice', 0, False))
    app.display_panel.composite_cb.setChecked(False)
    app._doc_combo.setCurrentIndex(0)
    QApplication.processEvents()
    app._adjustments.contrast = 0.5
    app.canvas._adjustments = app._adjustments
    app._apply_adjustments()
    app._doc_combo.setCurrentIndex(1)
    app._z_slider.setValue(1)                       # ch0 inactive: plane 0 -> 1
    app._doc_combo.setCurrentIndex(0)               # switch path
    QApplication.processEvents()
    shown = _pixel(app, W // 2, H // 2)[1]          # mid-grey third, contrast on plane 1's mean
    assert shown > 60, shown
    app._z_slider.setValue(0)
    app._z_slider.setValue(1)                       # scrub path: first frame of plane 1
    QApplication.processEvents()
    assert _pixel(app, W // 2, H // 2)[1] == shown


def test_inactive_pivot_is_measured_once_per_plane(app, tmp_path):
    from montaris.core.adjustments import ImageAdjustments
    path = tmp_path / "zc_means.tif"
    _write_zc_means(path)
    _open(app, path, z_result=('slice', 0, False))
    app._doc_combo.setCurrentIndex(0)
    QApplication.processEvents()
    app._adjustments.contrast = 0.5
    app.canvas._adjustments = app._adjustments
    app._apply_adjustments()
    app._doc_combo.setCurrentIndex(1)               # ch0 inactive from here on
    app._z_slider.setValue(1)
    QApplication.processEvents()
    real = ImageAdjustments.set_pivot
    calls = []

    def counting(self, data):
        calls.append(1)
        return real(self, data)

    with patch.object(ImageAdjustments, "set_pivot", counting):
        for _ in range(3):
            app._refresh_composite()
    assert calls == []                              # kept from the first measure


def test_restored_session_is_not_reused_for_another_file(app, tmp_path):
    two = tmp_path / "two.tif"
    _write_imagej_channels(two, [GREEN, RED])
    plain = tmp_path / "plain.tif"
    tifffile.imwrite(str(plain), np.zeros((H, W), dtype=np.uint16))

    def restore(folder):                            # as if plain.tif's session was restored
        app._session_dir = str(tmp_path / "session_plain")

    with patch.object(app, "_auto_detect_session", side_effect=restore):
        _open(app, [two, plain])
    assert app._active_doc_index == 1               # switched to a channel of two.tif
    assert app._session_dir is None                 # so Save Progress starts a new session


def test_restored_session_is_kept_when_no_switch_is_needed(app, tmp_path):
    plain = tmp_path / "plain.tif"
    tifffile.imwrite(str(plain), np.zeros((H, W), dtype=np.uint16))
    two = tmp_path / "two.tif"
    _write_imagej_channels(two, [GREEN, RED])
    kept = str(tmp_path / "session_two")

    def restore(folder):                            # as if two.tif's session was restored
        app._session_dir = kept

    with patch.object(app, "_auto_detect_session", side_effect=restore):
        _open(app, [plain, two])
    assert app._active_doc_index == 2               # two.tif's last channel, loaded last
    assert app._session_dir == kept


def test_existing_composite_is_merged_before_folder_prompts(opened_two_channel, tmp_path):
    app = opened_two_channel
    plain = tmp_path / "plain.tif"
    tifffile.imwrite(str(plain), np.zeros((H, W), dtype=np.uint16))
    seen = []
    with patch.object(app, "_auto_detect_session",
                      side_effect=lambda folder: seen.append(_pixel(app, 5, H // 2))):
        _open(app, plain)
    assert seen == [(0, 255, 0)]                    # the merge, not the new plain image


def test_full_redraw_stays_below_a_move_remainder(opened_two_channel):
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
    from PySide6.QtWidgets import QGraphicsPixmapItem
    app = opened_two_channel
    pm = QPixmap(4, 4)
    pm.fill(QColor(0, 0, 255))
    rem = QGraphicsPixmapItem(pm)
    rem.setOffset(2, 2)
    rem.setZValue(0)                     # first ROI's Move/Transform remainder: z 1 - 1
    app.canvas.scene().addItem(rem)
    app._refresh_composite()             # what the deferred full redraw does
    img = QImage(W, H, QImage.Format_ARGB32)
    img.fill(QColor(0, 0, 0))
    p = QPainter(img)
    app.canvas.scene().render(p, QRectF(0, 0, W, H), QRectF(0, 0, W, H))
    p.end()
    c = img.pixelColor(3, 3)
    assert (c.red(), c.green(), c.blue()) == (0, 0, 255)


# ── Final-review fixes ─────────────────────────────────────────────────

def test_image_row_names_the_channel_convert_to_labels_uses(opened_two_channel):
    app = opened_two_channel                            # ch1 active after the open
    row = app.layer_panel.list_widget.item(0)
    assert row.text() == app.layer_stack.image_layer.name == "GIJ_two_ch1"
    app._doc_combo.setCurrentIndex(0)
    QApplication.processEvents()
    assert app.layer_panel.list_widget.item(0).text() == "GIJ_two_ch0"
