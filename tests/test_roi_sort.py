"""A-Z toggle for the ROI Layers list (GitLab #2).

The toggle changes only how the list is shown: the layer stack keeps its
order (drawing order, exports, the "(n)" numbers), and switching it off
restores the original order. Selection follows the ROI, not the row.
"""
from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractItemView, QApplication

from montaris.layers import ImageLayer, ROILayer

# Stack order as drawn; A-Z ignoring case (worked out by hand):
# CA1so, MB, MO1, MO23, mo5, MO6a. Plain character order keeps the Allen
# layer suffixes in anatomical order (1, 2/3, 5, 6a), unlike number-aware sorting.
NAMES = ["MO6a", "CA1so", "MO23", "MB", "mo5", "MO1"]
SORTED = ["CA1so", "MB", "MO1", "MO23", "mo5", "MO6a"]


@pytest.fixture
def panel_app(app):
    app.layer_stack.set_image(ImageLayer("img", np.zeros((50, 60), dtype=np.uint8)))
    for name in NAMES:
        app.layer_stack.add_roi(ROILayer(name, 60, 50))
    app.layer_panel.refresh()
    QApplication.processEvents()
    return app


def _shown(panel):
    """ROI names in list order, and the stack index each row points at."""
    names, idxs = [], []
    for row in range(panel.list_widget.count()):
        data = panel.list_widget.item(row).data(Qt.UserRole)
        if data and data[0] == "roi":
            names.append(panel.list_widget.item(row).text())
            idxs.append(data[1])
    return names, idxs


def _current_roi(panel):
    data = panel.list_widget.currentItem().data(Qt.UserRole)
    return panel.layer_stack.get_roi(data[1]).name


def test_toggle_sorts_the_list_only_and_back(panel_app):
    panel = panel_app.layer_panel
    panel.sort_btn.click()
    names, idxs = _shown(panel)
    assert names == SORTED
    assert idxs == [NAMES.index(n) for n in SORTED]       # rows still point at their ROI
    assert [r.name for r in panel_app.layer_stack.roi_layers] == NAMES   # stack untouched
    assert panel.list_widget.dragDropMode() == QAbstractItemView.NoDragDrop

    panel.sort_btn.click()
    assert _shown(panel)[0] == NAMES
    assert panel.list_widget.dragDropMode() == QAbstractItemView.InternalMove


def test_navigation_follows_the_sorted_list(panel_app):
    app = panel_app
    panel = app.layer_panel
    panel.set_sort_alphabetical(True)
    assert panel.sort_btn.isChecked()

    # Colour-strip click on stack ROI 3 ("MB") selects MB's row.
    panel._on_nav_bar_clicked(NAMES.index("MB"))
    assert _current_roi(panel) == "MB"

    # Next/Previous step through the list as shown: MB -> MO1 -> MB.
    app._on_layer_selected(app.layer_stack.roi_layers[NAMES.index("MB")])
    panel._step_roi(1)
    assert app.canvas._active_layer.name == "MO1"
    assert _current_roi(panel) == "MO1"
    panel._step_roi(-1)
    assert app.canvas._active_layer.name == "MB"


def test_selection_stays_on_the_roi_when_sorting_moves_it(panel_app):
    app = panel_app
    panel = app.layer_panel
    panel.set_sort_alphabetical(True)
    roi = app.layer_stack.roi_layers[NAMES.index("CA1so")]
    panel.list_widget.setCurrentRow(panel.row_for_roi_index(NAMES.index("CA1so")))
    roi.name = "ZI"                      # renamed: moves from first to last row
    panel.refresh()
    assert _shown(panel)[0][-1] == "ZI"
    assert _current_roi(panel) == "ZI"

    # A newly added ROI is selected wherever it lands in the sorted list.
    app._on_roi_added()
    QApplication.processEvents()
    new_name = app.layer_stack.roi_layers[-1].name
    assert _current_roi(panel) == new_name


def test_toggling_keeps_a_multi_selection(panel_app):
    app = panel_app
    panel = app.layer_panel
    picked = [app.layer_stack.roi_layers[NAMES.index(n)] for n in ("MO6a", "CA1so")]
    app.canvas._selection.set(picked)
    QApplication.processEvents()
    for _ in range(2):                                  # on, then off again
        panel.sort_btn.click()
        rois = {panel._roi_for_list_item(it).name for it in panel.list_widget.selectedItems()}
        assert rois == {"MO6a", "CA1so"}


def test_drag_reorder_keeps_the_dragged_roi_selected(panel_app):
    panel = panel_app.layer_panel                       # stack order, drag enabled
    # Simulate dropping NAMES[0] ("MO6a") one place down: row 2 now holds it.
    panel.list_widget.setCurrentRow(2)
    panel.list_widget.blockSignals(True)
    a, b = panel.list_widget.item(1), panel.list_widget.item(2)
    da, db = a.data(Qt.UserRole), b.data(Qt.UserRole)
    a.setData(Qt.UserRole, db)
    b.setData(Qt.UserRole, da)                          # row 2 -> ("roi", 0) = MO6a
    panel.list_widget.blockSignals(False)
    panel._on_rows_moved()
    assert [r.name for r in panel_app.layer_stack.roi_layers][:2] == ["CA1so", "MO6a"]
    assert _current_roi(panel) == "MO6a"                # not CA1so, which took index 0


def test_move_and_insert_keep_rows_on_their_rois(panel_app):
    from unittest.mock import patch
    panel = panel_app.layer_panel
    panel.set_sort_alphabetical(True)
    mb = NAMES.index("MB")
    panel.list_widget.setCurrentRow(panel.row_for_roi_index(mb))
    with patch("montaris.widgets.layer_panel.QInputDialog.getInt", return_value=(1, True)):
        panel._move_roi_to(mb)                          # MB to stack position 1
    assert panel_app.layer_stack.roi_layers[0].name == "MB"
    assert _current_roi(panel) == "MB"
    panel._insert_roi_at(0)                             # empty ROI at the top
    for row in range(panel.list_widget.count()):
        item = panel.list_widget.item(row)
        data = item.data(Qt.UserRole)
        if data[0] == "roi":                            # every row names its own ROI
            assert item.text() == panel_app.layer_stack.roi_layers[data[1]].name


def test_position_actions_are_off_while_sorted(panel_app):
    from unittest.mock import patch
    from PySide6.QtWidgets import QMenu
    panel = panel_app.layer_panel
    shown = []

    class _Rec(QMenu):
        def exec(self, *a, **k):                        # record instead of blocking
            shown.append(self)

    def _menu_state():
        shown.clear()
        item = panel.list_widget.item(panel.row_for_roi_index(NAMES.index("MB")))
        with patch("montaris.widgets.layer_panel.QMenu", _Rec):
            panel._show_context_menu(panel.list_widget.visualItemRect(item).center())
        state = {}
        for m in [shown[0], *shown[0].findChildren(QMenu)]:
            for act in m.actions():
                state.setdefault(act.text(), []).append(act.isEnabled())
        return state

    assert _menu_state()["Move To Position..."] == [True]
    panel.set_sort_alphabetical(True)
    state = _menu_state()
    assert state["Move To Position..."] == [False]
    assert state["Empty ROI"] == [False, False]         # Insert Above / Insert Below


def test_undo_and_redo_select_the_rois_row_when_sorted(panel_app):
    app = panel_app
    panel = app.layer_panel
    panel.set_sort_alphabetical(True)
    app._on_roi_added()                                 # "ROI 7", sorts after "mo5"/"MO6a"
    QApplication.processEvents()
    added = app.layer_stack.roi_layers[-1]
    app.undo()
    assert added not in app.layer_stack.roi_layers
    app.redo()
    QApplication.processEvents()
    assert app.canvas._active_layer is added
    assert _current_roi(panel) == added.name


def test_delete_moves_to_the_next_row_shown(panel_app):
    app = panel_app
    panel = app.layer_panel
    panel.set_sort_alphabetical(True)          # CA1so, MB, MO1, MO23, mo5, MO6a
    app._on_layer_selected(app.layer_stack.roi_layers[NAMES.index("MB")])
    app.clear_active_roi()
    assert app.canvas._active_layer.name == "MO1"
    assert _current_roi(panel) == "MO1"


def test_delete_in_stack_order_is_unchanged(panel_app):
    app = panel_app
    app._on_layer_selected(app.layer_stack.roi_layers[NAMES.index("MB")])
    app.clear_active_roi()                      # MB was stack index 3
    assert app.canvas._active_layer.name == "mo5"


def test_merge_keeps_the_top_selected_row(panel_app):
    app = panel_app
    panel = app.layer_panel
    panel.set_sort_alphabetical(True)
    picked = [app.layer_stack.roi_layers[NAMES.index(n)] for n in ("CA1so", "MO6a")]
    app.canvas._selection.set(picked)
    QApplication.processEvents()
    panel._merge_selected()
    names = [r.name for r in app.layer_stack.roi_layers]
    assert "CA1so" in names and "MO6a" not in names


def _volume_app(app, order):
    """3D-mode panel over a stack built from ``order`` ("volA", "volB", "flat")."""
    from montaris.layers import MontageDocument, VolumeROILayer
    h, w = 10, 12
    vol = np.zeros((4, h, w), dtype=np.uint8)
    img = ImageLayer("stack", vol.max(axis=0))
    app.layer_stack.set_image(img)
    doc = MontageDocument(name="stack", image_layer=img, downsample_factor=1,
                          original_shape=(h, w), volume_data=vol, volume_axes="ZYX")
    doc.ensure_labels_3d()
    app._documents = [doc]
    app._active_doc_index = 0
    rois = {}
    for name in order:
        rois[name] = (ROILayer(name, w, h) if name == "flat"
                      else VolumeROILayer(doc, doc.reserve_label_id(name=name)))
    app.layer_stack.roi_layers.extend(rois[n] for n in order)
    app.layer_panel.refresh()
    app.layer_panel.set_3d_mode(True)                           # "flat" is not listed
    return rois


def test_3d_mode_next_skips_a_hidden_2d_roi(app):
    rois = _volume_app(app, ["volA", "volB", "flat"])
    app._on_layer_selected(rois["volB"])
    app.layer_panel._step_roi(1)                                # wraps over the shown rows
    assert app.canvas._active_layer is rois["volA"]             # not the hidden "flat"


def test_3d_mode_colour_strip_selects_the_right_row(app):
    rois = _volume_app(app, ["flat", "volA", "volB"])
    app.layer_panel._on_nav_bar_clicked(2)                      # volB's segment (stack index 2)
    item = app.layer_panel.list_widget.currentItem()
    assert item is not None and item.text() == "volB"
