"""The ROI properties panel's "Pixels" count follows edits, undo and redo.
Until 2.3.1 it was only computed when an ROI was selected, so a new ROI
kept showing 0 after it was drawn on."""
import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication


def _shown(app):
    return int(app.properties_panel.pixel_count_label.text().replace(",", ""))


def _stroke(app, points):
    def ev(kind, x, y, buttons=Qt.LeftButton):
        p = QPointF(app.canvas.mapFromScene(QPointF(x, y)))
        return QMouseEvent(kind, p, p, Qt.LeftButton, buttons, Qt.NoModifier)
    (x0, y0), rest = points[0], points[1:]
    app.canvas.mousePressEvent(ev(QEvent.MouseButtonPress, x0, y0))
    for x, y in rest:
        app.canvas.mouseMoveEvent(ev(QEvent.MouseMove, x, y))
    app.canvas.mouseReleaseEvent(ev(QEvent.MouseButtonRelease, *points[-1], Qt.NoButton))
    QApplication.processEvents()


def test_the_pixel_count_follows_drawing_undo_and_redo(app):
    from montaris.layers import ImageLayer
    app.layer_stack.set_image(ImageLayer("img", np.zeros((100, 120), np.uint8)))
    app.canvas.refresh_image()
    app.canvas.fit_to_window()
    app.layer_panel.refresh()
    app.layer_panel.add_btn.click()             # a new, empty ROI, selected
    QApplication.processEvents()
    roi = app.canvas._active_layer
    assert _shown(app) == 0
    app.tool_panel._select_tool("Brush")
    _stroke(app, [(20, 30), (40, 30), (60, 35)])
    first = int(np.count_nonzero(roi.mask))
    assert first > 0 and _shown(app) == first
    # (the first stroke merges into the ROI's Add step, so undo the second)
    _stroke(app, [(20, 70), (50, 70), (80, 75)])
    both = int(np.count_nonzero(roi.mask))
    assert both > first and _shown(app) == both
    app.undo()
    QApplication.processEvents()
    assert _shown(app) == first
    app.redo()
    QApplication.processEvents()
    assert _shown(app) == both


def test_the_pixel_count_follows_a_rectangle_outside_the_old_bounds(app):
    """Rectangle records its edit before it refreshes the ROI's bounds: the
    count must include pixels outside the bounds the ROI had before."""
    from montaris.layers import ImageLayer
    app.layer_stack.set_image(ImageLayer("img", np.zeros((100, 120), np.uint8)))
    app.canvas.refresh_image()
    app.canvas.fit_to_window()
    app.layer_panel.refresh()
    app.layer_panel.add_btn.click()
    QApplication.processEvents()
    roi = app.canvas._active_layer
    app.tool_panel._select_tool("Brush")
    _stroke(app, [(10, 10), (12, 10)])
    app.tool_panel._select_tool("Rectangle")
    _stroke(app, [(60, 60), (75, 70), (90, 80)])
    assert _shown(app) == int(np.count_nonzero(roi.mask)) > 0


def test_the_pixel_count_follows_pixels_clipped_by_flattening(app):
    """An ROI moved partly off the canvas loses those pixels when offsets are
    flattened (before saving or exporting)."""
    from montaris.layers import ImageLayer, ROILayer
    app.layer_stack.set_image(ImageLayer("img", np.zeros((40, 40), np.uint8)))
    app.canvas.refresh_image()
    roi = ROILayer("strip", 40, 40)
    roi.mask[10:14, 0:4] = 255
    app.layer_stack.add_roi(roi)
    app.layer_panel.refresh()
    app.properties_panel.set_layer(roi)
    assert _shown(app) == 16
    roi.offset_x = -2                                    # half of it off the left edge
    app._flatten_roi_offsets()
    QApplication.processEvents()
    assert int(np.count_nonzero(roi.mask)) == 8 and _shown(app) == 8
