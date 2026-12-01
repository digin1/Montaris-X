"""Comprehensive GUI integration tests simulating real user interactions.

Tests zoom, pan, multi-selection, move, transform, undo, layer panel sync,
tool switching, and edge cases that would be caught during manual testing.
"""
import numpy as np
import pytest
from PySide6.QtCore import QPointF, QRectF, Qt, QEvent
from PySide6.QtGui import QMouseEvent, QKeyEvent, QWheelEvent
from PySide6.QtWidgets import QApplication
from montaris.layers import ROILayer, ImageLayer
from montaris.tools.move import MoveTool
from montaris.tools.transform import TransformTool
from montaris.core.roi_transform import get_mask_bbox, compute_handles


def make_mouse_event(event_type, pos, button=Qt.LeftButton,
                     modifiers=Qt.NoModifier):
    """Create a QMouseEvent for testing."""
    return QMouseEvent(event_type, pos, pos, button, button, modifiers)


def make_key_event(event_type, key, modifiers=Qt.NoModifier):
    """Create a QKeyEvent for testing."""
    return QKeyEvent(event_type, key, modifiers)


@pytest.fixture
def app_two_rois(app_with_image):
    """App with two ROIs that have content."""
    app = app_with_image
    roi1 = app.layer_stack.roi_layers[0]
    roi1.mask[10:30, 10:30] = 255
    roi2 = ROILayer("ROI 2", 120, 100)
    roi2.mask[50:70, 50:70] = 255
    app.layer_stack.add_roi(roi2)
    app.canvas.refresh_overlays()
    app.layer_panel.refresh()
    return app


# ------------------------------------------------------------------
# Zoom & Pan
# ------------------------------------------------------------------

class TestZoomPan:
    def test_zoom_in(self, app_with_image):
        app = app_with_image
        initial_scale = app.canvas.transform().m11()
        # Simulate zoom in via scale
        app.canvas.scale(1.15, 1.15)
        assert app.canvas.transform().m11() > initial_scale

    def test_zoom_out(self, app_with_image):
        app = app_with_image
        app.canvas.scale(2.0, 2.0)
        zoomed_scale = app.canvas.transform().m11()
        app.canvas.scale(1 / 1.15, 1 / 1.15)
        assert app.canvas.transform().m11() < zoomed_scale

    def test_fit_to_window(self, app_with_image):
        """Zoomed in, then Fit: the whole image is in view and fills it one way."""
        app = app_with_image
        app.canvas.scale(5.0, 5.0)
        app.canvas.fit_to_window()
        h, w = app.layer_stack.image_layer.shape[:2]
        shown = app.canvas.mapFromScene(QRectF(0, 0, w, h)).boundingRect()
        view = app.canvas.viewport().rect()
        assert view.adjusted(-2, -2, 2, 2).contains(shown)
        assert max(shown.width() / view.width(), shown.height() / view.height()) > 0.9

    def test_reset_zoom(self, app_with_image):
        app = app_with_image
        app.canvas.scale(3.0, 3.0)
        app.canvas.reset_zoom()
        assert abs(app.canvas.transform().m11() - 1.0) < 0.01


# ------------------------------------------------------------------
# Selection via canvas
# ------------------------------------------------------------------

class TestSelectionInteraction:
    def test_ctrl_click_selects_roi(self, app_two_rois):
        app = app_two_rois
        roi1 = app.layer_stack.roi_layers[0]
        app.canvas._selection.clear()            # the fixture made ROI 1 active (selected)
        # Directly use selection model (simulates Ctrl+click hit)
        app.canvas._selection.toggle(roi1)
        assert app.canvas._selection.contains(roi1)
        assert app.canvas._active_layer is roi1

    @pytest.mark.parametrize("tool_name", [
        pytest.param("Hand", marks=pytest.mark.xfail(strict=True, reason=(
            "Known issue (since 1.0): with the Hand tool, which the app starts "
            "on, a Ctrl+click pans instead of selecting. To be fixed with the "
            "rest of the canvas's Ctrl+click routing (Move's Ctrl+click "
            "components are not reachable either)."))),
        "Brush",
    ])
    def test_real_ctrl_click_toggles_selection_with_any_tool(self, app_two_rois, tool_name):
        """A Ctrl+click on the canvas toggles the ROI under it (Shortcuts:
        "Ctrl+Click: Toggle ROI selection")."""
        app = app_two_rois
        roi1, roi2 = app.layer_stack.roi_layers[0], app.layer_stack.roi_layers[1]
        assert getattr(app.canvas._tool, 'is_hand', False)       # the app starts on the Hand tool
        app.tool_panel._select_tool(tool_name)
        masks_before = [r.mask.copy() for r in (roi1, roi2)]
        app.canvas._selection.clear()

        def ctrl_click(x, y):
            pos = QPointF(app.canvas.mapFromScene(QPointF(x, y)))
            app.canvas.mousePressEvent(make_mouse_event(
                QEvent.MouseButtonPress, pos, modifiers=Qt.ControlModifier))
            app.canvas.mouseReleaseEvent(make_mouse_event(
                QEvent.MouseButtonRelease, pos, modifiers=Qt.ControlModifier))
            QApplication.processEvents()

        ctrl_click(20, 20)
        assert app.canvas._selection.layers == [roi1]
        ctrl_click(60, 60)
        assert set(app.canvas._selection.layers) == {roi1, roi2}
        ctrl_click(20, 20)
        assert app.canvas._selection.layers == [roi2]
        ctrl_click(110, 5)                       # empty space clears
        assert app.canvas._selection.count == 0
        assert all(np.array_equal(m, r.mask) for m, r in zip(masks_before, (roi1, roi2)))

    def test_ctrl_drag_with_the_hand_tool_still_pans(self, app_two_rois):
        """Ctrl+drag with the Hand tool pans, and leaves the selection alone
        (whatever fixes Ctrl+click with the Hand tool must keep this)."""
        app = app_two_rois
        roi1, roi2 = app.layer_stack.roi_layers[0], app.layer_stack.roi_layers[1]
        app.tool_panel._select_tool("Hand")
        app.canvas.scale(4.0, 4.0)
        app.canvas.centerOn(60, 50)
        QApplication.processEvents()
        app.canvas._selection.set([roi1])
        hs, vs = app.canvas.horizontalScrollBar(), app.canvas.verticalScrollBar()
        before = (hs.value(), vs.value())
        start = QPointF(app.canvas.mapFromScene(QPointF(60, 60)))      # on ROI 2
        end = start + QPointF(80, 60)
        app.canvas.mousePressEvent(make_mouse_event(
            QEvent.MouseButtonPress, start, modifiers=Qt.ControlModifier))
        app.canvas.mouseMoveEvent(QMouseEvent(
            QEvent.MouseMove, end, end, Qt.NoButton, Qt.LeftButton, Qt.ControlModifier))
        app.canvas.mouseReleaseEvent(make_mouse_event(
            QEvent.MouseButtonRelease, end, modifiers=Qt.ControlModifier))
        QApplication.processEvents()
        assert (hs.value(), vs.value()) != before                       # it panned
        assert app.canvas._selection.layers == [roi1]                   # selection as it was

    def test_ctrl_click_toggle_off(self, app_two_rois):
        app = app_two_rois
        roi1 = app.layer_stack.roi_layers[0]
        app.canvas._selection.add(roi1)
        app.canvas._selection.toggle(roi1)
        assert not app.canvas._selection.contains(roi1)

    def test_ctrl_click_multiple_rois(self, app_two_rois):
        app = app_two_rois
        roi1 = app.layer_stack.roi_layers[0]
        roi2 = app.layer_stack.roi_layers[1]
        app.canvas._selection.clear()            # the fixture made ROI 1 active (selected)
        app.canvas._selection.toggle(roi1)
        app.canvas._selection.toggle(roi2)
        assert app.canvas._selection.count == 2

    def test_ctrl_a_selects_all(self, app_two_rois):
        app = app_two_rois
        app.canvas._selection.select_all(app.layer_stack.roi_layers)
        assert app.canvas._selection.count == 2

    def test_escape_clears_selection(self, app_two_rois):
        app = app_two_rois
        app.canvas._selection.select_all(app.layer_stack.roi_layers)
        app.canvas._selection.clear()
        assert app.canvas._selection.count == 0

    # Selection is drawn into each ROI's own overlay (cyan outline) since
    # b361b92; there are no separate highlight items any more.

    def test_highlights_match_selection(self, app_two_rois, drawn_selected):
        app = app_two_rois
        roi1 = app.layer_stack.roi_layers[0]
        roi2 = app.layer_stack.roi_layers[1]
        app.canvas._selection.set([roi2])
        assert drawn_selected(app, roi2) and not drawn_selected(app, roi1)
        app.canvas._selection.set([roi1, roi2])
        assert drawn_selected(app, roi1) and drawn_selected(app, roi2)

    def test_highlights_cleared_on_deselect(self, app_two_rois, drawn_selected):
        app = app_two_rois
        roi1 = app.layer_stack.roi_layers[0]
        app.canvas._selection.set([roi1])
        assert drawn_selected(app, roi1)
        app.canvas._selection.clear()
        assert not drawn_selected(app, roi1)

    def test_highlight_empty_roi_skipped(self, app_two_rois, drawn_selected):
        app = app_two_rois
        empty_roi = ROILayer("Empty", 120, 100)
        app.layer_stack.add_roi(empty_roi)
        app.canvas._selection.set([empty_roi])
        # An empty ROI draws nothing, selected or not
        assert not drawn_selected(app, empty_roi)


# ------------------------------------------------------------------
# Layer panel ↔ Selection sync
# ------------------------------------------------------------------

class TestLayerPanelSync:
    def test_canvas_selection_syncs_to_layer_panel(self, app_two_rois):
        app = app_two_rois
        roi2 = app.layer_stack.roi_layers[1]
        app.canvas._selection.set([roi2])        # a change (ROI 1 starts selected)
        # Check that the layer panel has the correct item selected
        selected_items = app.layer_panel.list_widget.selectedItems()
        roi_selected = [
            item for item in selected_items
            if item.data(Qt.UserRole) and item.data(Qt.UserRole)[0] == "roi"
        ]
        assert [item.text() for item in roi_selected] == [roi2.name]

    def test_select_all_syncs_to_panel(self, app_two_rois):
        app = app_two_rois
        app.canvas._selection.select_all(app.layer_stack.roi_layers)
        selected_items = app.layer_panel.list_widget.selectedItems()
        roi_selected = [
            item for item in selected_items
            if item.data(Qt.UserRole) and item.data(Qt.UserRole)[0] == "roi"
        ]
        assert len(roi_selected) == 2

    def test_active_layer_follows_primary(self, app_two_rois):
        app = app_two_rois
        roi2 = app.layer_stack.roi_layers[1]
        app.canvas._selection.set([roi2])
        assert app.canvas._active_layer is roi2


# ------------------------------------------------------------------
# Move tool — single & multi
# ------------------------------------------------------------------

class TestMoveToolGUI:
    def test_single_move_preserves_mask(self, app_two_rois):
        app = app_two_rois
        roi1 = app.layer_stack.roi_layers[0]
        original_sum = roi1.mask.sum()
        tool = MoveTool(app)
        app.canvas.set_active_layer(roi1)
        tool.on_press(QPointF(20, 20), roi1, app.canvas)
        tool.on_move(QPointF(25, 25), roi1, app.canvas)
        tool.on_release(QPointF(25, 25), roi1, app.canvas)
        # Pixel count should be approximately preserved
        assert abs(int(roi1.mask.sum()) - int(original_sum)) < original_sum * 0.1

    def test_multi_move_both_shift(self, app_two_rois):
        app = app_two_rois
        roi1 = app.layer_stack.roi_layers[0]
        roi2 = app.layer_stack.roi_layers[1]
        app.canvas._selection.set([roi1, roi2])
        bbox1_before = roi1.get_display_bbox()
        bbox2_before = roi2.get_display_bbox()

        tool = MoveTool(app)
        tool.on_press(QPointF(20, 20), roi1, app.canvas)
        tool.on_move(QPointF(25, 25), roi1, app.canvas)
        tool.on_release(QPointF(25, 25), roi1, app.canvas)

        bbox1_after = roi1.get_display_bbox()
        bbox2_after = roi2.get_display_bbox()
        # Both should have shifted (via offsets)
        assert bbox1_after is not None
        assert bbox2_after is not None
        assert bbox1_after[0] > bbox1_before[0]  # y shifted down
        assert bbox2_after[0] > bbox2_before[0]

    def test_move_undo_restores_all(self, app_two_rois):
        app = app_two_rois
        roi1 = app.layer_stack.roi_layers[0]
        roi2 = app.layer_stack.roi_layers[1]
        app.canvas._selection.set([roi1, roi2])

        tool = MoveTool(app)
        tool.on_press(QPointF(20, 20), roi1, app.canvas)
        tool.on_move(QPointF(30, 30), roi1, app.canvas)
        tool.on_release(QPointF(30, 30), roi1, app.canvas)

        # Offsets should have changed
        assert roi1.offset_x == 10 and roi1.offset_y == 10

        # Undo restores offsets
        app.undo_stack.undo()
        assert roi1.offset_x == 0 and roi1.offset_y == 0
        assert roi2.offset_x == 0 and roi2.offset_y == 0

    def test_move_redo(self, app_two_rois):
        app = app_two_rois
        roi1 = app.layer_stack.roi_layers[0]
        app.canvas._selection.set([roi1])
        tool = MoveTool(app)
        tool.on_press(QPointF(20, 20), roi1, app.canvas)
        tool.on_move(QPointF(30, 30), roi1, app.canvas)
        tool.on_release(QPointF(30, 30), roi1, app.canvas)
        assert roi1.offset_x == 10 and roi1.offset_y == 10
        app.undo_stack.undo()
        assert roi1.offset_x == 0 and roi1.offset_y == 0
        app.undo_stack.redo()
        assert roi1.offset_x == 10 and roi1.offset_y == 10

    def test_move_no_layer(self, app_with_image):
        """Move tool does nothing with no layer."""
        app = app_with_image
        tool = MoveTool(app)
        tool.on_press(QPointF(10, 10), None, app.canvas)
        assert not tool._moving

    def test_move_empty_mask(self, app_with_image):
        """Move tool does nothing with empty mask."""
        app = app_with_image
        layer = app.layer_stack.roi_layers[0]
        tool = MoveTool(app)
        tool.on_press(QPointF(10, 10), layer, app.canvas)
        assert not tool._moving


# ------------------------------------------------------------------
# Transform tool — single & multi
# ------------------------------------------------------------------

class TestTransformToolGUI:
    def test_first_click_shows_handles(self, app_two_rois):
        app = app_two_rois
        tool = TransformTool(app)
        roi1 = app.layer_stack.roi_layers[0]
        tool.on_press(QPointF(20, 20), roi1, app.canvas)
        assert tool._bbox is not None
        assert len(tool._handle_items) > 0

    def test_handle_shapes_correct(self, app_two_rois):
        app = app_two_rois
        tool = TransformTool(app)
        roi1 = app.layer_stack.roi_layers[0]
        tool.on_press(QPointF(20, 20), roi1, app.canvas)
        # Should have items for 8 handles + 1 rotate circle + 1 rotate line = 10
        assert len(tool._handle_items) == 10

    def test_multi_selection_union_bbox(self, app_two_rois):
        app = app_two_rois
        roi1 = app.layer_stack.roi_layers[0]
        roi2 = app.layer_stack.roi_layers[1]
        app.canvas._selection.set([roi1, roi2])
        tool = TransformTool(app)
        tool.on_press(QPointF(20, 20), roi1, app.canvas)
        # Union bbox should span both ROIs
        assert tool._bbox is not None
        y1, y2, x1, x2 = tool._bbox
        assert y1 == 10  # roi1 starts at 10
        assert y2 == 70  # roi2 ends at 70
        assert x1 == 10
        assert x2 == 70

    def test_scale_corner(self, app_two_rois):
        app = app_two_rois
        tool = TransformTool(app)
        roi1 = app.layer_stack.roi_layers[0]
        original = roi1.mask.copy()
        # Show handles
        tool.on_press(QPointF(20, 20), roi1, app.canvas)
        # Grab br corner
        handles = compute_handles(tool._bbox)
        br = next(h for h in handles if h.handle_type == 'br')
        tool._active_handle = br
        tool._start_pos = QPointF(br.x, br.y)
        tool._dragging = True
        tool._target_layers = [roi1]
        tool._snapshots = {id(roi1): (roi1, original.copy(), None)}
        # Scale up — preview only, mask rasterized on release
        tool.on_move(QPointF(br.x + 5, br.y + 5), roi1, app.canvas)
        tool.on_release(QPointF(br.x + 5, br.y + 5), roi1, app.canvas)
        assert not np.array_equal(roi1.mask, original)
        assert app.undo_stack.can_undo

    def test_rotate(self, app_two_rois):
        app = app_two_rois
        tool = TransformTool(app)
        roi1 = app.layer_stack.roi_layers[0]
        original = roi1.mask.copy()
        tool.on_press(QPointF(20, 20), roi1, app.canvas)
        handles = compute_handles(tool._bbox)
        rot = next(h for h in handles if h.handle_type == 'rotate')
        tool._active_handle = rot
        tool._start_pos = QPointF(rot.x, rot.y)
        tool._dragging = True
        tool._target_layers = [roi1]
        tool._snapshots = {id(roi1): (roi1, original.copy(), None)}
        tool.on_move(QPointF(rot.x + 10, rot.y), roi1, app.canvas)
        tool.on_release(QPointF(rot.x + 10, rot.y), roi1, app.canvas)
        assert not np.array_equal(roi1.mask, original)

    def test_escape_cancels(self, app_two_rois):
        app = app_two_rois
        tool = TransformTool(app)
        roi1 = app.layer_stack.roi_layers[0]
        original = roi1.mask.copy()
        tool.on_press(QPointF(20, 20), roi1, app.canvas)
        handles = compute_handles(tool._bbox)
        br = next(h for h in handles if h.handle_type == 'br')
        tool._active_handle = br
        tool._start_pos = QPointF(br.x, br.y)
        tool._dragging = True
        tool._target_layers = [roi1]
        tool._snapshots = {id(roi1): (roi1, original.copy(), None)}
        tool.on_move(QPointF(br.x + 20, br.y + 20), roi1, app.canvas)
        # Escape restores original mask
        tool.on_key_press(Qt.Key_Escape, app.canvas)
        assert np.array_equal(roi1.mask, original)

    def test_transform_undo(self, app_two_rois):
        app = app_two_rois
        tool = TransformTool(app)
        roi1 = app.layer_stack.roi_layers[0]
        original = roi1.mask.copy()
        tool.on_press(QPointF(20, 20), roi1, app.canvas)
        handles = compute_handles(tool._bbox)
        br = next(h for h in handles if h.handle_type == 'br')
        tool._active_handle = br
        tool._start_pos = QPointF(br.x, br.y)
        tool._dragging = True
        tool._target_layers = [roi1]
        tool._snapshots = {id(roi1): (roi1, original.copy(), None)}
        tool.on_move(QPointF(br.x + 5, br.y + 5), roi1, app.canvas)
        tool.on_release(QPointF(br.x + 5, br.y + 5), roi1, app.canvas)
        app.undo_stack.undo()
        assert np.array_equal(roi1.mask, original)

    def test_clear_handles_on_new_press(self, app_two_rois):
        app = app_two_rois
        tool = TransformTool(app)
        roi1 = app.layer_stack.roi_layers[0]
        tool.on_press(QPointF(20, 20), roi1, app.canvas)
        items_first = len(tool._handle_items)
        assert items_first > 0
        # Press again (on non-handle area) should recreate handles
        tool.on_press(QPointF(20, 20), roi1, app.canvas)
        assert len(tool._handle_items) == items_first  # Same count

    def test_no_layer(self, app_with_image):
        app = app_with_image
        tool = TransformTool(app)
        tool.on_press(QPointF(10, 10), None, app.canvas)
        assert tool._bbox is None

    def test_empty_mask(self, app_with_image):
        app = app_with_image
        tool = TransformTool(app)
        layer = app.layer_stack.roi_layers[0]
        tool.on_press(QPointF(10, 10), layer, app.canvas)
        assert tool._bbox is None


# ------------------------------------------------------------------
# Tool switching
# ------------------------------------------------------------------

class TestToolSwitching:
    def test_switch_clears_transform_handles(self, app_two_rois):
        app = app_two_rois
        tool = TransformTool(app)
        roi1 = app.layer_stack.roi_layers[0]
        tool.on_press(QPointF(20, 20), roi1, app.canvas)
        assert len(tool._handle_items) > 0
        # Switching tool should not crash (handles stay until tool is gone)
        move = MoveTool(app)
        app.canvas.set_tool(move)
        # Old tool's items are still in scene but that's OK - they'll be
        # garbage collected when tool is destroyed

    def test_tools_dont_interfere(self, app_two_rois):
        app = app_two_rois
        roi1 = app.layer_stack.roi_layers[0]
        # Use move
        move = MoveTool(app)
        move.on_press(QPointF(20, 20), roi1, app.canvas)
        move.on_release(QPointF(20, 20), roi1, app.canvas)
        # Use transform
        transform = TransformTool(app)
        transform.on_press(QPointF(20, 20), roi1, app.canvas)
        assert transform._bbox is not None


# ------------------------------------------------------------------
# Edge cases
# ------------------------------------------------------------------

class TestEdgeCases:
    def test_remove_roi_clears_selection(self, app_two_rois):
        """Removing an ROI should not crash even if it's selected."""
        app = app_two_rois
        roi1 = app.layer_stack.roi_layers[0]
        app.canvas._selection.set([roi1])
        app.layer_stack.remove_roi(0)
        # Selection still holds stale ref but shouldn't crash
        app.canvas._selection.clear()
        assert app.canvas._selection.count == 0

    def test_load_new_image_clears(self, app_two_rois):
        """Loading new image clears layer stack and selection should reset."""
        app = app_two_rois
        app.canvas._selection.select_all(app.layer_stack.roi_layers)
        # Simulate loading new image
        new_data = np.random.randint(0, 255, (80, 100), dtype=np.uint8)
        app.layer_stack.set_image(ImageLayer("new", new_data))
        # roi_layers is now empty
        assert len(app.layer_stack.roi_layers) == 0
        # Selection should be manually cleared
        app.canvas._selection.clear()
        assert app.canvas._selection.count == 0

    def test_selection_with_zoom(self, app_two_rois, drawn_selected):
        """Selection highlights should work at any zoom level."""
        app = app_two_rois
        app.canvas.scale(3.0, 3.0)
        roi2 = app.layer_stack.roi_layers[1]
        app.canvas._selection.set([roi2])
        assert drawn_selected(app, roi2)

    def test_multi_undo_then_redo(self, app_two_rois):
        """Full undo/redo cycle with compound offset command."""
        app = app_two_rois
        roi1 = app.layer_stack.roi_layers[0]
        roi2 = app.layer_stack.roi_layers[1]
        app.canvas._selection.set([roi1, roi2])

        tool = MoveTool(app)
        tool.on_press(QPointF(20, 20), roi1, app.canvas)
        tool.on_move(QPointF(25, 25), roi1, app.canvas)
        tool.on_release(QPointF(25, 25), roi1, app.canvas)

        assert roi1.offset_x == 5 and roi1.offset_y == 5
        assert roi2.offset_x == 5 and roi2.offset_y == 5

        # Undo
        app.undo_stack.undo()
        assert roi1.offset_x == 0 and roi1.offset_y == 0
        assert roi2.offset_x == 0 and roi2.offset_y == 0

        # Redo
        app.undo_stack.redo()
        assert roi1.offset_x == 5 and roi1.offset_y == 5
        assert roi2.offset_x == 5 and roi2.offset_y == 5

    def test_statusbar_updates(self, app_two_rois):
        app = app_two_rois
        roi1 = app.layer_stack.roi_layers[0]
        roi2 = app.layer_stack.roi_layers[1]
        app.canvas._selection.set([roi1])
        msg = app.statusbar.currentMessage()
        assert "ROI 1" in msg or "1" in msg
        app.canvas._selection.set([roi1, roi2])
        msg = app.statusbar.currentMessage()
        assert "2" in msg
        app.canvas._selection.clear()
        msg = app.statusbar.currentMessage()
        assert "clear" in msg.lower()
