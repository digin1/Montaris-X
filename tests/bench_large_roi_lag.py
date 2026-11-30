"""Lag benchmark for editing very large ROIs (MB, CP/striatum) on the real
``test.tif`` + ``test.zip``: select, tick-box hide/show, and image redraws.

Not collected by pytest. Offscreen by default; numbers are medians in ms.

Usage:
    LD_LIBRARY_PATH="" python3 tests/bench_large_roi_lag.py
    LD_LIBRARY_PATH="" python3 tests/bench_large_roi_lag.py --rois MB,CP --n 5 \\
        --composite path/to/two_channel_imagej.tif

Reference, 2026-11-30, 32-core Linux, offscreen, ``--n 3``, before (0f4f136)
-> after the large-ROI lag fixes, at fit zoom 0.0982:
    MB select 363 -> 254, hide 1029 -> 1, show 940 -> 135
    CP select 521 -> 283, hide  892 -> 1, show 1137 -> 157
At zoom 1.0 most ROIs are off-screen, so both were already fast (MB select
~180, show ~95). Single-view redraw 79 -> 49; two-channel 74 MP composite
redraw 376 -> 328 (the image-redraw copy is skipped on Windows, X11 at
24/32-bit, and offscreen; macOS and Wayland still copy).

Safe to run: windows use a throwaway settings file (never the user's Montaris
settings, so Save Progress is off and nothing is auto-saved), every dialog
that could block is patched, and the windows are never closed.
"""
from __future__ import annotations

import argparse
import os
import shutil
import statistics
import sys
import tempfile
import time
from contextlib import ExitStack
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)          # this checkout, not an installed copy

from PySide6.QtCore import QSettings, Qt  # noqa: E402
from PySide6.QtGui import QTransform  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QDialog, QInputDialog, QMessageBox,
)

import montaris.app  # noqa: E402
from montaris.app import MontarisApp  # noqa: E402
from montaris.io.image_io import load_image, probe_tiff  # noqa: E402
from montaris.layers import ImageLayer  # noqa: E402

TIF_PATH = os.path.join(_PROJECT_ROOT, "test.tif")
ZIP_PATH = os.path.join(_PROJECT_ROOT, "test.zip")


_SCRATCH = tempfile.mkdtemp(prefix="montaris-bench-")   # removed on every exit path


class _ScratchSettings(QSettings):
    """QSettings on a throwaway file, whatever the app asks for."""

    def __init__(self, *args, **kwargs):
        super().__init__(os.path.join(_SCRATCH, "settings.ini"), QSettings.IniFormat)


def _new_window(qa):
    with patch.object(montaris.app, "QSettings", _ScratchSettings):
        win = MontarisApp()
    win._auto_save_initial_session = lambda *a, **k: None
    win._update_last_dir = lambda *a, **k: None
    win.resize(1700, 1000)
    win.show()
    qa.processEvents()
    return win


def _fail_dialog(_parent, title, message, *args, **kwargs):
    raise SystemExit(f"{title}: {message}")


def _patch_blocking_dialogs(stack):
    """Answer, or exit on, every dialog a run can raise: offscreen, a modal
    one would wait forever."""
    stack.enter_context(patch.object(QInputDialog, "getItem",
                                     return_value=("1x (Original)", True)))
    stack.enter_context(patch.object(QMessageBox, "question",
                                     return_value=QMessageBox.No))
    for name in ("warning", "critical"):
        stack.enter_context(patch.object(QMessageBox, name, side_effect=_fail_dialog))
    stack.enter_context(patch.object(QDialog, "exec", return_value=QDialog.Rejected))


def _median_ms(qa, fn, n):
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        qa.processEvents()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rois", default="MB,CP")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--zooms", default="fit,1.0")
    ap.add_argument("--composite", help="a 2-channel ImageJ TIFF to time composite redraws")
    opts = ap.parse_args()
    for path in (TIF_PATH, ZIP_PATH, opts.composite):
        if path and not os.path.isfile(path):
            ap.error(f"not found: {path}")   # an error dialog would hang offscreen
    if opts.composite:
        probe = probe_tiff(opts.composite)
        if not probe or probe["is_zstack"] or probe.get("n_channels", 1) < 2:
            ap.error("--composite needs a 2D TIFF with an ImageJ channel axis")
    names = opts.rois.split(",")

    qa = QApplication.instance() or QApplication([])
    win = _new_window(qa)
    win.layer_stack.set_image(ImageLayer("test", load_image(TIF_PATH)))
    win.canvas.refresh_image()
    win.canvas.fit_to_window()
    with patch.object(win, "_ask_replace_or_keep", return_value="keep"):
        win.import_roi_zip(ZIP_PATH)
    qa.processEvents()
    fit = abs(win.canvas.transform().m11())
    rois = {r.name: r for r in win.layer_stack.roi_layers}
    missing = [n for n in names if n not in rois]
    if missing:
        ap.error(f"not in test.zip: {', '.join(missing)}")
    panel, canvas = win.layer_panel, win.canvas

    print(f"{len(rois)} ROIs; fit zoom {fit:.4f}; median of {opts.n} (ms)")
    for z in opts.zooms.split(","):
        zoom = fit if z == "fit" else float(z)
        for name in names:
            roi = rois[name]
            # Time switching to it from another ROI, not re-selecting it
            other = next(r for r in win.layer_stack.roi_layers if r is not roi)
            y1, y2, x1, x2 = roi.get_bbox()
            canvas.setTransform(QTransform.fromScale(zoom, zoom))
            canvas.centerOn((x1 + x2) / 2, (y1 + y2) / 2)
            canvas.refresh_overlays()
            qa.processEvents()

            def select():
                win._select_roi_layer(other)
                qa.processEvents()
                t0 = time.perf_counter()
                win._select_roi_layer(roi)
                qa.processEvents()
                return (time.perf_counter() - t0) * 1000

            sel = statistics.median(select() for _ in range(opts.n))
            item = panel.list_widget.item(
                panel.row_for_roi_index(win.layer_stack.roi_layers.index(roi)))
            hides, shows = [], []
            for _ in range(opts.n):
                hides.append(_median_ms(qa, lambda: item.setCheckState(Qt.Unchecked), 1))
                shows.append(_median_ms(qa, lambda: item.setCheckState(Qt.Checked), 1))
            print(f"zoom {zoom:<7.4f} {name:<4} select {sel:6.0f}  "
                  f"hide {statistics.median(hides):6.0f}  show {statistics.median(shows):6.0f}")

    print(f"single-view redraw {_median_ms(qa, canvas.refresh_image, opts.n):6.0f}")
    if opts.composite:
        # A fresh window: test.tif would reject channels of another size.
        cwin = _new_window(qa)
        cwin.open_image([opts.composite])
        qa.processEvents()
        if not (cwin._composite_mode and len(cwin._documents) >= 2):
            sys.exit(f"{opts.composite} did not open as a multi-channel composite")
        print(f"composite redraw   {_median_ms(qa, cwin._refresh_composite, opts.n):6.0f}")
    sys.stdout.flush()
    shutil.rmtree(_SCRATCH, ignore_errors=True)
    # No win.close(): skip teardown (the settings it saves are throwaway).
    os._exit(0)


if __name__ == "__main__":
    try:
        with ExitStack() as _dialogs:
            _patch_blocking_dialogs(_dialogs)
            main()
    finally:   # sys.exit / errors (main itself ends with os._exit)
        shutil.rmtree(_SCRATCH, ignore_errors=True)
