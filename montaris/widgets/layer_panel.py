import random
import numpy as np
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QListWidget, QListWidgetItem,
    QPushButton, QLabel, QColorDialog, QInputDialog, QMenu, QAbstractItemView,
    QMessageBox, QSlider, QCheckBox, QDialog, QGridLayout,
)
from PySide6.QtCore import Signal, Qt, QItemSelectionModel
from PySide6.QtGui import QColor, QIcon, QPixmap, QAction, QPainter, QFont, QPen

from montaris.layers import ROILayer, ROI_COLORS, generate_unique_roi_name
from montaris import theme as _theme
from montaris.widgets import AnimatedButton

try:
    import qtawesome as qta
    _HAS_QTA = True
except ImportError:
    _HAS_QTA = False


def _qta_btn(icon_name, text, fixed_width=None):
    """Create an AnimatedButton with a QtAwesome icon, or plain text fallback."""
    if _HAS_QTA:
        color = '#dcdcdc' if _theme.is_dark() else '#333'
        btn = AnimatedButton(qta.icon(icon_name, color=color), f" {text}" if text else "")
    else:
        btn = AnimatedButton(text)
    if fixed_width:
        btn.setFixedWidth(fixed_width)
    return btn


class _AutoColorUndoCommand:
    """Undo/redo for auto-color contrast reassignment."""

    def __init__(self, changes):
        # Store (roi_ref, old_color, new_color) — keyed by object identity,
        # not index, so reordering ROIs doesn't break undo.
        self._changes = changes

    def undo(self):
        for roi, old_color, _new_color in self._changes:
            roi.color = old_color

    def redo(self):
        for roi, _old_color, new_color in self._changes:
            roi.color = new_color

    @property
    def byte_size(self):
        return len(self._changes) * 48


class PlaceholderListWidget(QListWidget):
    """QListWidget that shows placeholder text when empty."""

    def __init__(self, placeholder="", parent=None):
        super().__init__(parent)
        self._placeholder = placeholder

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.count() == 0 and self._placeholder:
            p = QPainter(self.viewport())
            p.setPen(QPen(QColor(130, 130, 130)))
            f = QFont()
            f.setPointSize(9)
            f.setItalic(True)
            p.setFont(f)
            p.drawText(self.viewport().rect(), Qt.AlignCenter, self._placeholder)
            p.end()


# ---------------------------------------------------------------------------
# Color palette dialog (B.12)
# ---------------------------------------------------------------------------

class ColorPaletteDialog(QDialog):
    def __init__(self, current_color, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Choose Color")
        self._selected = None
        layout = QVBoxLayout(self)

        grid = QGridLayout()
        for i, c in enumerate(ROI_COLORS):
            btn = QPushButton()
            btn.setFixedSize(28, 28)
            btn.setStyleSheet(f"background: rgb({c[0]},{c[1]},{c[2]}); border: 1px solid #555;")
            btn.clicked.connect(lambda checked, color=c: self._pick(color))
            grid.addWidget(btn, i // 5, i % 5)
        layout.addLayout(grid)

        custom_btn = QPushButton("Custom...")
        custom_btn.clicked.connect(self._custom)
        layout.addWidget(custom_btn)

        self._current = current_color

    def _pick(self, color):
        self._selected = color
        self.accept()

    def _custom(self):
        color = QColorDialog.getColor(
            QColor(*self._current), self,
            options=QColorDialog.DontUseNativeDialog,
        )
        if color.isValid():
            self._selected = (color.red(), color.green(), color.blue())
            self.accept()

    @property
    def selected_color(self):
        return self._selected


# ---------------------------------------------------------------------------
# ROI navigation bar (G.13)
# ---------------------------------------------------------------------------

class ROINavBar(QWidget):
    roi_clicked = Signal(int)  # emits roi index

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(20)
        self._segments = []  # list of (fraction, color, roi_index)

    def set_segments(self, segments):
        self._segments = segments
        self.update()

    def paintEvent(self, event):
        if not self._segments:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)
        w = self.width()
        x = 0
        for frac, color, _ in self._segments:
            seg_w = max(1, int(frac * w))
            p.fillRect(int(x), 0, seg_w, self.height(), QColor(*color))
            x += seg_w
        p.end()

    def mousePressEvent(self, event):
        if not self._segments:
            return
        click_x = event.position().x()
        w = self.width()
        x = 0
        for frac, color, idx in self._segments:
            seg_w = max(1, int(frac * w))
            if x <= click_x < x + seg_w:
                self.roi_clicked.emit(idx)
                return
            x += seg_w


# ---------------------------------------------------------------------------
# Layer panel
# ---------------------------------------------------------------------------

class LayerPanel(QWidget):
    # 3D voxel counting (refresh) reads at most this many voxels at a time.
    _CHUNK_VOXELS = 1 << 24

    selection_changed = Signal(object)
    visibility_changed = Signal()
    # One ROI's visibility tick box was toggled (the app redraws only it).
    roi_visibility_toggled = Signal(object)
    roi_added = Signal()
    roi_removed = Signal(int)
    all_cleared = Signal()
    convert_to_labels_requested = Signal()

    def __init__(self, layer_stack, parent=None):
        super().__init__(parent)
        self.layer_stack = layer_stack
        # The ROI list as it was at the last refresh(). Each row's ("roi", i)
        # data indexes this snapshot. refresh(), _row_for_roi,
        # _on_external_selection_changed, _step_roi and shown_rois resolve
        # rows through it, so they stay right between a stack change (drag,
        # move, insert, undo) and the next refresh. The click/edit/menu
        # handlers index the live stack instead and rely on refresh()
        # following every roi_layers change.
        self._listed_rois = ()
        self._updating = False
        self._selection_model = None
        # When True the panel shows only VolumeROILayers — toggled by the
        # main app while the 3D viewer is open, so 2D-only ROIs don't clutter
        # the list (they can't be painted/erased in 3D anyway).
        self._mode_3d = False
        # Document whose 3D ROIs the 3D view edits (None = not in 3D / one).
        self._3d_edit_doc = None
        # When True the list shows ROIs A-Z by name. Display only: the
        # layer stack keeps its order (drawing order, exports, numbering).
        self._sort_alpha = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)

        # Header with ROI count (G.22) — styled to match section headers
        self.header = QLabel("  ROI Layers")
        self.header.setFixedHeight(26)
        self.header.setStyleSheet(_theme.section_header_style())
        layout.addWidget(self.header)

        # Toggle all visibility (B.14)
        self.show_all_cb = QCheckBox("Show All")
        self.show_all_cb.setChecked(True)
        self.show_all_cb.setStyleSheet(_theme.checkbox_style())
        self.show_all_cb.toggled.connect(self._toggle_all_visibility)
        top_row = QHBoxLayout()
        top_row.addWidget(self.show_all_cb)
        top_row.addStretch()
        # Sort toggle: list A-Z by name, click again for the original order.
        self.sort_btn = _qta_btn('fa6s.arrow-down-a-z', "A-Z")
        self.sort_btn.setCheckable(True)
        self.sort_btn.setToolTip(
            "List ROIs alphabetically by name (click again for the original order).\n"
            "Only the list changes: ROI numbers, drawing order and exports stay the same.\n"
            "Drag-to-reorder, Insert Above/Below and Move To Position are off while sorted."
        )
        self.sort_btn.setStyleSheet(_theme.layer_toggle_btn_style())
        self.sort_btn.toggled.connect(self.set_sort_alphabetical)
        top_row.addWidget(self.sort_btn)
        layout.addLayout(top_row)

        # Nav bar (G.13)
        self.nav_bar = ROINavBar(self)
        self.nav_bar.roi_clicked.connect(self._on_nav_bar_clicked)
        layout.addWidget(self.nav_bar)

        self.list_widget = PlaceholderListWidget("No ROIs — draw or import to begin")
        self.list_widget.setStyleSheet(_theme.list_widget_style())
        # Reserve vertical space for the ROI list so sibling docks (Display
        # Settings, Image Adjustments) can't squeeze it below a useful size
        # when they expand.
        self.list_widget.setMinimumHeight(300)
        self.list_widget.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list_widget.setDragDropMode(QAbstractItemView.InternalMove)
        self.list_widget.setDefaultDropAction(Qt.MoveAction)
        self.list_widget.currentRowChanged.connect(self._on_selection_changed)
        self.list_widget.itemSelectionChanged.connect(self._on_multi_selection_changed)
        self.list_widget.itemChanged.connect(self._on_item_changed)
        self.list_widget.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list_widget.customContextMenuRequested.connect(self._show_context_menu)
        self.list_widget.model().rowsMoved.connect(self._on_rows_moved)
        layout.addWidget(self.list_widget)

        # ROI action buttons — row 1: Add / Delete
        _lb_style = _theme.layer_btn_style()
        row1 = QHBoxLayout()
        row1.setSpacing(4)

        self.add_btn = _qta_btn('fa6s.plus', "Add ROI", fixed_width=None)
        self.add_btn.setToolTip("Add ROI layer")
        self.add_btn.setStyleSheet(_lb_style)
        self.add_btn.clicked.connect(lambda: self.roi_added.emit())
        row1.addWidget(self.add_btn)

        self.remove_btn = _qta_btn('fa6s.minus', "Delete", fixed_width=None)
        self.remove_btn.setToolTip("Remove selected ROI")
        self.remove_btn.setStyleSheet(_lb_style)
        self.remove_btn.clicked.connect(self._remove_selected)
        row1.addWidget(self.remove_btn)

        row1.addStretch()
        layout.addLayout(row1)

        # ROI action buttons — row 2: Duplicate / Merge / Delete All
        row2 = QHBoxLayout()
        row2.setSpacing(4)

        self.dup_btn = _qta_btn('fa6s.clone', "Duplicate")
        self.dup_btn.setToolTip("Duplicate selected ROI")
        self.dup_btn.setStyleSheet(_lb_style)
        self.dup_btn.clicked.connect(self._duplicate_selected)
        row2.addWidget(self.dup_btn)

        self.merge_btn = _qta_btn('fa6s.object-group', "Merge")
        self.merge_btn.setToolTip("Merge selected ROIs")
        self.merge_btn.setStyleSheet(_lb_style)
        self.merge_btn.clicked.connect(self._merge_selected)
        row2.addWidget(self.merge_btn)

        self.clear_all_btn = _qta_btn('fa6s.trash-can', "Delete All")
        self.clear_all_btn.setToolTip("Remove all ROIs")
        self.clear_all_btn.setStyleSheet(_lb_style)
        self.clear_all_btn.clicked.connect(self._clear_all)
        row2.addWidget(self.clear_all_btn)

        row2.addStretch()
        layout.addLayout(row2)

        # ROI action buttons — row 3: Previous / Next / Toggle Overlay
        row3 = QHBoxLayout()
        row3.setSpacing(4)

        self.prev_roi_btn = _qta_btn('fa6s.chevron-left', "Previous")
        self.prev_roi_btn.setToolTip("Previous ROI")
        self.prev_roi_btn.setStyleSheet(_lb_style)
        self.prev_roi_btn.clicked.connect(lambda: self._step_roi(-1))
        row3.addWidget(self.prev_roi_btn)

        self.next_roi_btn = _qta_btn('fa6s.chevron-right', "Next")
        self.next_roi_btn.setToolTip("Next ROI")
        self.next_roi_btn.setStyleSheet(_lb_style)
        self.next_roi_btn.clicked.connect(lambda: self._step_roi(1))
        row3.addWidget(self.next_roi_btn)

        self.overlay_btn = _qta_btn('fa6s.eye', "Overlay")
        self.overlay_btn.setToolTip("Toggle ROI Overlay")
        self.overlay_btn.setStyleSheet(_lb_style)
        self.overlay_btn.setCheckable(True)
        self.overlay_btn.clicked.connect(self._toggle_overlay)
        row3.addWidget(self.overlay_btn)

        row3.addStretch()
        layout.addLayout(row3)

        self.rename_btn = None
        self.color_btn = None
        self.random_color_btn = None

        # Global opacity slider removed — now in main toolbar only

    def refresh_theme(self):
        """Re-apply theme-dependent styles after a theme switch."""
        self.header.setStyleSheet(_theme.section_header_style())
        lb = _theme.layer_btn_style()
        for btn in (self.add_btn, self.remove_btn, self.dup_btn, self.merge_btn,
                    self.clear_all_btn, self.prev_roi_btn, self.next_roi_btn,
                    self.overlay_btn):
            btn.setStyleSheet(lb)
        self.sort_btn.setStyleSheet(_theme.layer_toggle_btn_style())
        self.show_all_cb.setStyleSheet(_theme.checkbox_style())
        self.list_widget.setStyleSheet(_theme.list_widget_style())
        if _HAS_QTA:
            color = '#dcdcdc' if _theme.is_dark() else '#333'
            self.add_btn.setIcon(qta.icon('fa6s.plus', color=color))
            self.remove_btn.setIcon(qta.icon('fa6s.minus', color=color))
            self.dup_btn.setIcon(qta.icon('fa6s.clone', color=color))
            self.merge_btn.setIcon(qta.icon('fa6s.object-group', color=color))
            self.clear_all_btn.setIcon(qta.icon('fa6s.trash-can', color=color))
            self.prev_roi_btn.setIcon(qta.icon('fa6s.chevron-left', color=color))
            self.next_roi_btn.setIcon(qta.icon('fa6s.chevron-right', color=color))
            self.sort_btn.setIcon(qta.icon('fa6s.arrow-down-a-z', color=color))
            icon_name = getattr(self.overlay_btn, '_qta_name', 'fa6s.eye')
            self.overlay_btn.setIcon(qta.icon(icon_name, color=color))
        # Rebuild ROI item icons so number text matches the new theme
        self.refresh()

    def refresh(self):
        self._updating = True
        prev_row = self.list_widget.currentRow()
        # Remember which ROI was current, so it stays current even when it
        # moves to another row (A-Z after a rename, a drag, Move To, insert).
        prev_roi = self._roi_for_list_item(self.list_widget.currentItem())
        self.list_widget.clear()

        roi_layers = self.layer_stack.roi_layers
        self._listed_rois = tuple(roi_layers)
        # In 3D mode, hide 2D-only ROIs — they can't be painted/erased in
        # the 3D view and would just be dead rows for the user. The full
        # roi_layers list is still what ``data[1]`` indexes into below, so
        # downstream handlers (remove, selection sync) keep working.
        visible_rois = [
            (i, roi) for i, roi in enumerate(roi_layers)
            if not self._mode_3d or getattr(roi, 'is_volume', False)
        ]

        # Header with count (G.22) — reflect filtered count when in 3D mode.
        if self._mode_3d:
            self.header.setText(f"  3D ROI Layers ({len(visible_rois)})")
        else:
            self.header.setText(f"  ROI Layers ({len(roi_layers)})")

        if self.layer_stack.image_layer:
            item = QListWidgetItem(self.layer_stack.image_layer.name)
            item.setData(Qt.UserRole, ("image", 0))
            item.setFlags(item.flags() & ~Qt.ItemIsUserCheckable & ~Qt.ItemIsDragEnabled)
            self.list_widget.addItem(item)

        px_counts = []
        # For large ROI sets, use bbox area as proxy to avoid
        # O(n) RLE decodes just for the layer panel pixel counts.
        use_bbox_area = len(visible_rois) > 20

        # 3D voxel-count batch: ``VolumeROILayer.voxel_count()`` and
        # ``get_volume_bbox()`` each do ``labels_3d == lid`` (a full-
        # volume mask allocation + scan, ~200 ms on a 350M-voxel
        # uint16 file). Calling them per-ROI in the per-ROI loop blows
        # up to ~40 s on the GQR183 file with 195 skeleton labels —
        # the user-reported "open 3D viewer is slow" path. One pass over
        # the labelled voxels, a chunk of ``_CHUNK_VOXELS`` at a time,
        # gives counts for every label id at once. Computed lazily so
        # 2D-only sessions pay nothing.
        #
        # Sparse uint32 guard: ``load_volume_labels`` preserves real
        # uint32 ids; a single stray voxel value of 2_000_000_000
        # would make bincount allocate 16 GB of int64. Switch to
        # ``np.unique(..., return_counts=True)`` (sort-based, slower
        # ~3 s but O(unique) memory) when the doc's meta-max suggests
        # the dense bincount would be huge.
        bincount_for_doc: dict[int, np.ndarray | dict[int, int] | None] = {}
        BINCOUNT_MAX = 1 << 20  # 1M entries → 8 MB int64 array

        def _voxel_count_3d(roi):
            doc = roi._doc
            doc_key = id(doc)
            if doc_key not in bincount_for_doc:
                lab = doc.labels_3d
                if lab is None or lab.size == 0 or not doc.labels_meta:
                    bincount_for_doc[doc_key] = None
                else:
                    # ``np.bincount`` allocates ``(arr.max()+1) * 8``
                    # bytes. uint8/uint16 are bounded
                    # (max 256 / 65536 entries). For uint32 a stray id
                    # in the billions would OOM (16 GB int64); guard
                    # via the ACTUAL ``arr.max()`` (one O(n) scan)
                    # before deciding. Sparse uint32 falls back to
                    # ``np.unique`` (sort-based, slower but bounded
                    # memory).
                    if lab.dtype == np.uint32:
                        lbl_max = int(lab.max())
                    else:
                        lbl_max = int(np.iinfo(lab.dtype).max)
                    meta_max = max(0, max(int(k) for k in doc.labels_meta.keys()))
                    # The dense count array has one int64 per id up to
                    # ``max(largest voxel id, largest meta id)``. Both
                    # bounds matter: a sparse bogus meta key (e.g.
                    # imported sidecar with id 2_000_000_000) makes it
                    # huge even when the voxels are dense.
                    bincount_bound = max(lbl_max, meta_max)
                    # Count the labelled voxels only, a chunk of at most
                    # _CHUNK_VOXELS at a time: labels are usually sparse, so
                    # this skips bincount's int64 copy of the whole volume
                    # (3.5 GB, ~2-6 s on a 446M-voxel stack), and a dense
                    # stack's temporaries stay chunk-sized. Id 0's count
                    # (an imported sidecar may list it) is what is left.
                    dense = bincount_bound <= BINCOUNT_MAX
                    totals = (np.zeros(meta_max + 1, dtype=np.int64) if dense else {})
                    background = lab.size
                    with np.nditer(lab, flags=['external_loop', 'buffered'],
                                   order='K', buffersize=self._CHUNK_VOXELS) as chunks:
                        for chunk in chunks:
                            labelled = chunk[chunk != 0]
                            if not labelled.size:
                                continue
                            background -= labelled.size
                            if dense:
                                part = np.bincount(labelled)
                                if part.size > totals.size:
                                    totals = np.concatenate(
                                        [totals, np.zeros(part.size - totals.size, np.int64)])
                                totals[:part.size] += part
                            else:
                                ids, sizes = np.unique(labelled, return_counts=True)
                                for lid_, n_ in zip(ids.tolist(), sizes.tolist()):
                                    totals[lid_] = totals.get(lid_, 0) + n_
                    totals[0] = background
                    bincount_for_doc[doc_key] = totals
            counts = bincount_for_doc[doc_key]
            if counts is None:
                return 0
            lid = roi.label_id
            if isinstance(counts, dict):
                return int(counts.get(lid, 0))
            return int(counts[lid]) if 0 <= lid < counts.size else 0

        # (name, position, item) per listed ROI in stack order; added to the
        # list afterwards, A-Z when sorting. The "(n)" number is the ROI's
        # place in the unsorted list (the stack, or the 3D-only subset while
        # the 3D viewer is open), so it is the same in either order.
        entries = []
        for display_idx, (i, roi) in enumerate(visible_rois):
            icon = self._color_icon(roi.color, number=display_idx + 1)
            # 3D ROIs: report whole-volume voxel count via the cached
            # bincount above (single pass for the whole document).
            if getattr(roi, 'is_volume', False):
                px_count = _voxel_count_3d(roi)
                px_counts.append(px_count)
                item = QListWidgetItem(roi.name)
                item.setIcon(icon)
                item.setData(Qt.UserRole, ("roi", i))
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsEditable)
                item.setCheckState(Qt.Checked if roi.visible else Qt.Unchecked)
                if self._3d_edit_doc is not None and roi._doc is not self._3d_edit_doc:
                    item.setForeground(QColor(136, 136, 136))
                    item.setToolTip("On another channel: the 3D view does not show or edit it")
                entries.append((roi.name, display_idx, item))
                continue
            bbox = roi.get_bbox()
            if bbox is None:
                px_count = 0
            elif use_bbox_area:
                y1, y2, x1, x2 = bbox
                px_count = (y2 - y1) * (x2 - x1)
            else:
                y1, y2, x1, x2 = bbox
                px_count = int(np.count_nonzero(roi.get_mask_crop((y1, y2, x1, x2))))
            px_counts.append(px_count)
            item = QListWidgetItem(roi.name)
            item.setIcon(icon)
            item.setData(Qt.UserRole, ("roi", i))
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsEditable)
            item.setCheckState(Qt.Checked if roi.visible else Qt.Unchecked)
            entries.append((roi.name, display_idx, item))

        if self._sort_alpha:
            # Case-insensitive A-Z; equal names keep stack order. Plain
            # character order (not "natural" number order) keeps Allen layer
            # suffixes in anatomical order: MO1, MO23, MO5, MO6a, MO6b.
            entries.sort(key=lambda e: (e[0].casefold(), e[1]))
        for _name, _pos, item in entries:
            self.list_widget.addItem(item)

        # Update nav bar (G.13) — reuse precomputed pixel counts
        self._update_nav_bar(px_counts)

        # Restore the previous selection: the same ROI if it is still listed,
        # else the same row.
        row = self._row_for_roi(prev_roi) if prev_roi is not None else -1
        if row < 0 and 0 <= prev_row < self.list_widget.count():
            row = prev_row
        if row >= 0:
            self.list_widget.setCurrentRow(row)

        self._updating = False

    def set_sort_alphabetical(self, enabled):
        """List ROIs A-Z by name (True) or in their stack order (False).

        Display only: the layer stack keeps its order. Drag-to-reorder is
        off while sorted, since a drop there would make the A-Z order the
        real order.
        """
        enabled = bool(enabled)
        if self.sort_btn.isChecked() != enabled:
            self.sort_btn.setChecked(enabled)  # re-enters through toggled
            return
        if self._sort_alpha == enabled:
            return
        self._sort_alpha = enabled
        self.list_widget.setDragDropMode(
            QAbstractItemView.NoDragDrop if enabled else QAbstractItemView.InternalMove
        )
        # Reorder the existing rows rather than rebuilding them: keeps the
        # current and every selected row, and skips refresh()'s pixel/voxel
        # counting, which is the same in either order.
        widget = self.list_widget
        current = widget.currentItem()
        selected = widget.selectedItems()

        def _key(item):
            kind, index = item.data(Qt.UserRole)
            is_roi = kind == "roi"                # the image row stays first
            name = item.text().casefold() if enabled and is_roi else ""
            return is_roi, name, index

        was_updating = self._updating
        self._updating = True
        widget.setUpdatesEnabled(False)
        widget.blockSignals(True)
        try:
            items = [widget.takeItem(0) for _ in range(widget.count())]
            for item in sorted(items, key=_key):
                widget.addItem(item)
            for item in selected:
                item.setSelected(True)
            if current is not None:
                widget.setCurrentItem(current, QItemSelectionModel.NoUpdate)
        finally:
            widget.blockSignals(False)
            widget.setUpdatesEnabled(True)
            self._updating = was_updating

    def row_for_roi_index(self, roi_index):
        """Return the list row showing ROI ``roi_index`` of the stack, or -1."""
        for row in range(self.list_widget.count()):
            data = self.list_widget.item(row).data(Qt.UserRole)
            if data and data[0] == "roi" and data[1] == roi_index:
                return row
        return -1

    def shown_rois(self):
        """The listed ROIs in list order (A-Z when sorted, 3D-only in 3D mode)."""
        rois = []
        for row in range(self.list_widget.count()):
            roi = self._roi_for_list_item(self.list_widget.item(row))
            if roi is not None:
                rois.append(roi)
        return rois

    def _selected_roi_indices_in_list_order(self):
        """Stack indices of the selected ROI rows, top row first."""
        indices = []
        for row in range(self.list_widget.count()):
            item = self.list_widget.item(row)
            data = item.data(Qt.UserRole)
            if item.isSelected() and data and data[0] == "roi":
                indices.append(data[1])
        return indices

    def _roi_for_list_item(self, item):
        """Return the ROI object a list row shows (None for the image row)."""
        data = item.data(Qt.UserRole) if item is not None else None
        if data and data[0] == "roi" and 0 <= data[1] < len(self._listed_rois):
            return self._listed_rois[data[1]]
        return None

    def _row_for_roi(self, roi):
        """Return the list row showing this ROI object, or -1."""
        for row in range(self.list_widget.count()):
            if self._roi_for_list_item(self.list_widget.item(row)) is roi:
                return row
        return -1

    def _update_nav_bar(self, px_counts=None):
        roi_layers = self.layer_stack.roi_layers
        visible_rois = [
            (i, roi) for i, roi in enumerate(roi_layers)
            if not self._mode_3d or getattr(roi, 'is_volume', False)
        ]
        if px_counts is None:
            px_counts = []
            use_bbox_area = len(visible_rois) > 20
            for _i, roi in visible_rois:
                if getattr(roi, 'is_volume', False):
                    if use_bbox_area:
                        vbbox = roi.get_volume_bbox()
                        if vbbox is None:
                            px_counts.append(0)
                        else:
                            z1, z2, y1, y2, x1, x2 = vbbox
                            px_counts.append((z2 - z1) * (y2 - y1) * (x2 - x1))
                    else:
                        px_counts.append(roi.voxel_count())
                    continue
                bbox = roi.get_bbox()
                if bbox is None:
                    px_counts.append(0)
                elif use_bbox_area:
                    y1, y2, x1, x2 = bbox
                    px_counts.append((y2 - y1) * (x2 - x1))
                else:
                    y1, y2, x1, x2 = bbox
                    px_counts.append(int(np.count_nonzero(roi.get_mask_crop((y1, y2, x1, x2)))))
        total = sum(max(1, c) for c in px_counts) if px_counts else 1
        segments = []
        for display_idx, (i, roi) in enumerate(visible_rois):
            frac = max(1, px_counts[display_idx]) / total
            segments.append((frac, roi.color, i))
        self.nav_bar.set_segments(segments)

    def _on_nav_bar_clicked(self, roi_index):
        # Select the clicked ROI's row (which may be anywhere when sorted A-Z)
        row = self.row_for_roi_index(roi_index)
        if row >= 0:
            self.list_widget.setCurrentRow(row)

    def update_image_row(self):
        """Show the active image's name on the image row after the image was
        swapped (another channel loaded or selected). Renames the row in
        place, so the ROI rows, their order and the selection stay as they are.
        In 2D, Convert to Labels acts on this image, so the row must name it
        (in the 3D viewer it converts the volume being edited instead)."""
        image_layer = self.layer_stack.image_layer
        item = self.list_widget.item(0)
        data = item.data(Qt.UserRole) if item is not None else None
        if image_layer is not None and data and data[0] == "image":
            self._updating = True
            item.setText(image_layer.name)
            self._updating = False
        else:
            self.refresh()

    def set_layer_stack(self, layer_stack):
        """Swap the LayerStack this panel displays (used by grid switching)."""
        self.layer_stack = layer_stack
        self._updating = True
        self.list_widget.clearSelection()
        self.list_widget.setCurrentRow(-1)
        self._updating = False
        self.refresh()

    def set_3d_mode(self, enabled, *, edit_doc=None):
        """Filter list to VolumeROILayers only while the 3D viewer is open.

        ``edit_doc``: with several z-stack channels, the document whose 3D
        ROIs the 3D view shows and edits; other documents' 3D ROIs are
        greyed. Cleared when leaving 3D. One list rebuild either way.
        Called from MontarisApp on 3D-view enter/exit. Idempotent — safe to
        call with the current state.
        """
        enabled = bool(enabled)
        if not enabled:
            edit_doc = None
        if self._mode_3d == enabled and self._3d_edit_doc is edit_doc:
            return
        self._mode_3d = enabled
        self._3d_edit_doc = edit_doc
        self.refresh()

    def set_selection_model(self, model):
        """Connect to a SelectionModel for bidirectional sync.

        Disconnects the previous model first to avoid stale signals.
        """
        if self._selection_model is not None:
            try:
                self._selection_model.changed.disconnect(
                    self._on_external_selection_changed)
            except RuntimeError:
                pass  # already disconnected
        self._selection_model = model
        model.changed.connect(self._on_external_selection_changed)
        # Sync the new model's current selection into the list widget
        self._on_external_selection_changed(model.layers)

    def _on_multi_selection_changed(self):
        """Push list-widget multi-selection into SelectionModel."""
        if self._updating or self._selection_model is None:
            return
        layers = []
        for item in self.list_widget.selectedItems():
            data = item.data(Qt.UserRole)
            if data and data[0] == "roi":
                layer = self.layer_stack.get_roi(data[1])
                if layer:
                    layers.append(layer)
        self._updating = True
        self._selection_model.set(layers)
        self._updating = False

    def _on_external_selection_changed(self, layers):
        """Update list widget selection when SelectionModel changes externally."""
        if self._updating:
            return
        self._updating = True
        # Suppress all visual updates during bulk selection
        self.list_widget.setUpdatesEnabled(False)
        self.list_widget.blockSignals(True)
        self.list_widget.clearSelection()
        primary_item = None
        layer_ids = {id(l) for l in layers}
        primary_id = id(layers[0]) if layers else None
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            roi = self._roi_for_list_item(item)
            if roi is not None and id(roi) in layer_ids:
                item.setSelected(True)
                if id(roi) == primary_id:
                    primary_item = item
        if primary_item is not None:
            self.list_widget.setCurrentItem(
                primary_item, QItemSelectionModel.Current
            )
        self.list_widget.blockSignals(False)
        self.list_widget.setUpdatesEnabled(True)
        self._updating = False
        # Emit selection_changed for primary so app syncs active_layer
        if layers:
            self.selection_changed.emit(layers[0])

    def _color_icon(self, color, number=None):
        """Create a colour-square icon, optionally prefixed with a number."""
        if number is None:
            pixmap = QPixmap(16, 16)
            pixmap.fill(QColor(*color))
            return QIcon(pixmap)
        from PySide6.QtGui import QPainter, QFont, QFontMetrics
        font = QFont()
        font.setPixelSize(12)
        fm = QFontMetrics(font)
        num_text = f"({number})"
        text_w = fm.horizontalAdvance(num_text) + 2
        sq = 12  # colour square size
        gap = 3
        total_w = text_w + gap + sq
        h = 16
        pixmap = QPixmap(total_w, h)
        pixmap.fill(QColor(0, 0, 0, 0))  # transparent
        painter = QPainter(pixmap)
        painter.setFont(font)
        text_color = QColor('#dcdcdc') if _theme.is_dark() else QColor('#333')
        painter.setPen(text_color)
        painter.drawText(0, fm.ascent() + (h - fm.height()) // 2, num_text)
        painter.fillRect(text_w + gap, (h - sq) // 2, sq, sq, QColor(*color))
        painter.end()
        return QIcon(pixmap)

    def _on_selection_changed(self, row):
        if row < 0 or self._updating:
            return
        item = self.list_widget.item(row)
        if item is None:
            return
        data = item.data(Qt.UserRole)
        if data and data[0] == "roi":
            layer = self.layer_stack.get_roi(data[1])
            self.selection_changed.emit(layer)

    def _on_item_changed(self, item):
        if self._updating:
            return
        data = item.data(Qt.UserRole)
        if data and data[0] == "roi":
            roi = self.layer_stack.get_roi(data[1])
            if roi:
                # Check visibility toggle
                new_visible = item.checkState() == Qt.Checked
                if roi.visible != new_visible:
                    roi.visible = new_visible
                    self.roi_visibility_toggled.emit(roi)
                    return
                # Inline rename (B.9): detect text change
                raw_text = item.text()
                # Strip index prefix for actual name
                # Format: "1. Name"
                name_part = raw_text
                if ". " in name_part:
                    name_part = name_part.split(". ", 1)[1]
                if name_part and name_part != roi.name:
                    # Name uniqueness (B.10)
                    validated = generate_unique_roi_name(
                        name_part, self.layer_stack.roi_layers
                    )
                    roi.name = validated
                    self.refresh()

    def _get_selected_roi_indices(self):
        """Return sorted list of ROI indices from selected items."""
        indices = []
        for item in self.list_widget.selectedItems():
            data = item.data(Qt.UserRole)
            if data and data[0] == "roi":
                indices.append(data[1])
        return sorted(indices)

    def _on_rows_moved(self):
        """Handle drag-drop reorder by syncing list widget order back to layer_stack."""
        if self._updating:
            return
        # Read the new order from the list widget
        new_order = []
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            data = item.data(Qt.UserRole)
            if data and data[0] == "roi":
                new_order.append(data[1])

        if not new_order:
            return

        # Reorder the roi_layers list to match the new widget order
        old_layers = list(self.layer_stack.roi_layers)
        new_layers = []
        for idx in new_order:
            if 0 <= idx < len(old_layers):
                new_layers.append(old_layers[idx])

        # Only update if we got all layers
        if len(new_layers) == len(old_layers):
            self.layer_stack.roi_layers[:] = new_layers
            self.layer_stack.changed.emit()

        # Refresh to fix UserRole data indices
        self.refresh()

    def _show_context_menu(self, pos):
        item = self.list_widget.itemAt(pos)
        if not item:
            return
        data = item.data(Qt.UserRole)
        if not data:
            return

        if data[0] == "image":
            menu = QMenu(self)
            convert_action = QAction("Convert to Labels", self)
            convert_action.triggered.connect(
                lambda _checked=False: self.convert_to_labels_requested.emit()
            )
            menu.addAction(convert_action)
            menu.exec(self.list_widget.mapToGlobal(pos))
            return
        if data[0] != "roi":
            return

        menu = QMenu(self)
        selected_indices = self._get_selected_roi_indices()

        dup_action = QAction("Duplicate", self)
        dup_action.triggered.connect(self._duplicate_selected)
        menu.addAction(dup_action)

        if len(selected_indices) >= 2:
            merge_action = QAction("Merge Selected", self)
            merge_action.triggered.connect(self._merge_selected)
            menu.addAction(merge_action)

        menu.addSeparator()

        insert_above_menu = menu.addMenu("Insert Above")
        ins_above_blank = QAction("Empty ROI", self)
        ins_above_blank.triggered.connect(lambda: self._insert_roi_at(data[1]))
        insert_above_menu.addAction(ins_above_blank)
        ins_above_roi = QAction("From .roi File(s)...", self)
        ins_above_roi.triggered.connect(lambda: self._insert_roi_from_file(data[1], "roi"))
        insert_above_menu.addAction(ins_above_roi)
        ins_above_png = QAction("From PNG Mask(s)...", self)
        ins_above_png.triggered.connect(lambda: self._insert_roi_from_file(data[1], "png"))
        insert_above_menu.addAction(ins_above_png)

        insert_below_menu = menu.addMenu("Insert Below")
        ins_below_blank = QAction("Empty ROI", self)
        ins_below_blank.triggered.connect(lambda: self._insert_roi_at(data[1] + 1))
        insert_below_menu.addAction(ins_below_blank)
        ins_below_roi = QAction("From .roi File(s)...", self)
        ins_below_roi.triggered.connect(lambda: self._insert_roi_from_file(data[1] + 1, "roi"))
        insert_below_menu.addAction(ins_below_roi)
        ins_below_png = QAction("From PNG Mask(s)...", self)
        ins_below_png.triggered.connect(lambda: self._insert_roi_from_file(data[1] + 1, "png"))
        insert_below_menu.addAction(ins_below_png)

        # Move to position (B.22)
        move_to_action = QAction("Move To Position...", self)
        move_to_action.triggered.connect(lambda: self._move_roi_to(data[1]))
        menu.addAction(move_to_action)

        # Above / below / position mean stack order, which the A-Z list hides
        # (the same reason drag-to-reorder is off while sorted).
        if self._sort_alpha:
            for act in (ins_above_blank, ins_above_roi, ins_above_png,
                        ins_below_blank, ins_below_roi, ins_below_png,
                        move_to_action):
                act.setEnabled(False)

        menu.addSeparator()

        if len(selected_indices) >= 2:
            export_ij_action = QAction(f"Export {len(selected_indices)} ROIs as .roi", self)
            export_ij_action.triggered.connect(lambda: self._export_selected_rois("imagej"))
            menu.addAction(export_ij_action)

            export_png_action = QAction(f"Export {len(selected_indices)} ROIs as PNG", self)
            export_png_action.triggered.connect(lambda: self._export_selected_rois("png"))
            menu.addAction(export_png_action)
        else:
            export_ij_action = QAction("Export as ImageJ .roi", self)
            export_ij_action.triggered.connect(lambda: self._export_single_roi(data[1], "imagej"))
            menu.addAction(export_ij_action)

            export_png_action = QAction("Export as PNG", self)
            export_png_action.triggered.connect(lambda: self._export_single_roi(data[1], "png"))
            menu.addAction(export_png_action)

        menu.addSeparator()

        rename_action = QAction("Rename...", self)
        rename_action.triggered.connect(self._rename_selected)
        menu.addAction(rename_action)

        color_action = QAction("Change Color...", self)
        color_action.triggered.connect(self._change_color)
        menu.addAction(color_action)

        random_action = QAction("Random Color", self)
        random_action.triggered.connect(self._random_color)
        menu.addAction(random_action)

        auto_color_action = QAction("Auto-Color for Contrast", self)
        auto_color_action.triggered.connect(self._auto_color_contrast)
        auto_color_action.setEnabled(len(self.layer_stack.roi_layers) >= 2)
        menu.addAction(auto_color_action)

        menu.addSeparator()

        delete_action = QAction("Delete", self)
        delete_action.triggered.connect(self._remove_selected)
        menu.addAction(delete_action)

        clear_action = QAction("Clear All ROIs", self)
        clear_action.triggered.connect(self._clear_all)
        menu.addAction(clear_action)

        menu.exec(self.list_widget.mapToGlobal(pos))

    def _remove_selected(self):
        indices = self._get_selected_roi_indices()
        if not indices:
            # Fallback to current row
            row = self.list_widget.currentRow()
            item = self.list_widget.item(row)
            if item:
                data = item.data(Qt.UserRole)
                if data and data[0] == "roi":
                    indices = [data[1]]
        if not indices:
            return
        # Delete confirmation (B.8)
        count = len(indices)
        msg = f"Delete {count} ROI(s)?" if count > 1 else "Delete this ROI?"
        reply = QMessageBox.question(self, "Confirm Delete", msg,
                                     QMessageBox.Yes | QMessageBox.No)
        if reply != QMessageBox.Yes:
            return
        # Build undo entries before removing
        app = self.window()
        entries = []
        for idx in sorted(indices):
            if 0 <= idx < len(self.layer_stack.roi_layers):
                entries.append((idx, self.layer_stack.roi_layers[idx]))

        # Silent-clear selection and active layer before removing to avoid
        # signal cascades accessing deleted layer references
        if hasattr(app, 'canvas'):
            app.canvas._active_layer = None
            app.canvas._selection._layers.clear()

        # Construct the undo command BEFORE releasing 3D labels — its
        # __init__ snapshots labels_3d voxels + labels_meta for any
        # VolumeROILayers in the entries, and that snapshot must happen
        # while the volume is still intact.
        undo_cmd = None
        if entries and hasattr(app, 'undo_stack'):
            from montaris.core.undo import RemoveROIUndoCommand
            undo_cmd = RemoveROIUndoCommand(self.layer_stack, entries)

        # Zero voxels + drop meta for any 3D ROIs in the deletion set so
        # the labels volume stays consistent with the sidebar. Without
        # this, the wrapper disappears from the list but the voxels
        # linger in labels_3d → visible in the 3D viewer + written to
        # the next session save.
        for _i, roi in entries:
            if getattr(roi, 'is_volume', False):
                doc = getattr(roi, '_doc', None)
                lid = getattr(roi, 'label_id', None)
                if doc is not None and lid is not None:
                    doc.release_label_id(int(lid))

        for idx in sorted(indices, reverse=True):
            if 0 <= idx < len(self.layer_stack.roi_layers):
                self.layer_stack.roi_layers.pop(idx)

        if undo_cmd is not None:
            app.undo_stack.push(undo_cmd)
        # Now emit signals after state is consistent
        self.layer_stack.changed.emit()
        if hasattr(app, 'canvas'):
            app.canvas.refresh_overlays()
        # Keep the 3D overlay in sync so deleted voxels disappear from
        # the vispy viewer, not just the sidebar.
        if getattr(app, '_view3d_panel', None) is not None:
            app._view3d_panel.refresh_labels()
        self.refresh()
        if hasattr(app, 'properties_panel'):
            app.properties_panel.set_layer(None)

    def _clear_all(self):
        """Remove all ROIs (B.7)."""
        if not self.layer_stack.roi_layers:
            return
        reply = QMessageBox.question(
            self, "Clear All", f"Remove all {len(self.layer_stack.roi_layers)} ROIs?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        # Build undo entries before clearing.
        entries = list(enumerate(self.layer_stack.roi_layers))
        app = self.window()
        # Construct the undo command first — its __init__ snapshots 3D
        # voxels + meta while the labels volume is still intact. Releasing
        # the 3D labels before the snapshot would lose voxels permanently.
        undo_cmd = None
        if entries and hasattr(app, 'undo_stack'):
            from montaris.core.undo import RemoveROIUndoCommand
            undo_cmd = RemoveROIUndoCommand(self.layer_stack, entries)
        # Bulk-clear 3D voxels + meta in ONE pass per doc instead of
        # ``release_label_id`` per ROI. Each release_label_id does
        # ``labels_3d == lid`` (a full 348M-voxel mask scan + write
        # on the GQR neuron file) — 195 ROIs × ~150 ms = ~30 s freeze
        # the user reported as "delete all is extremely slow". Since
        # we're clearing EVERYTHING, a single ``labels_3d.fill(0)``
        # is enough.
        # MontageDocument is a dataclass (unhashable by default), so
        # dedupe by id() — a single doc with N VolumeROILayers should
        # only be cleared once.
        volume_docs: dict[int, object] = {}
        for _i, roi in entries:
            if getattr(roi, 'is_volume', False):
                doc = getattr(roi, '_doc', None)
                if doc is not None:
                    volume_docs.setdefault(id(doc), doc)
        for doc in volume_docs.values():
            if doc.labels_3d is not None:
                doc.labels_3d.fill(0)
            doc.labels_meta.clear()
            doc.labels_next_id = 1
        self.layer_stack.roi_layers.clear()
        self.layer_stack._color_index = 0
        if undo_cmd is not None:
            app.undo_stack.push(undo_cmd)
        self.all_cleared.emit()

    def _duplicate_selected(self):
        row = self.list_widget.currentRow()
        item = self.list_widget.item(row)
        if not item or not (data := item.data(Qt.UserRole)) or data[0] != "roi":
            QMessageBox.information(self, "Duplicate", "Select an ROI to duplicate.")
            return
        self.layer_stack.duplicate_roi(data[1])
        self.refresh()
        # ``duplicate_roi`` reserves a new label id in ``doc.labels_meta``;
        # the 3D viewer's cached ``_labels_meta_keys`` is stale until we
        # tell it. Without this, the next paint stroke into the new ROI
        # would route through the cmap-only fast path with a LUT that
        # has no slot for the new id — voxels would render as
        # background (slot 0). For 2D duplicates the canvas refresh is
        # enough; for 3D we need a labels-overlay rebuild to assign
        # the new slot.
        app = self.window()
        if (getattr(app, '_view3d_panel', None) is not None
                and hasattr(app._view3d_panel, 'refresh_labels')):
            app._view3d_panel.refresh_labels()
        self.visibility_changed.emit()

    def _merge_selected(self):
        # The top selected row is the one kept (A-Z when sorted), as it is
        # in stack order.
        indices = self._selected_roi_indices_in_list_order()
        if len(indices) < 2:
            QMessageBox.information(self, "Merge", "Select at least 2 ROIs to merge.")
            return
        layers = [self.layer_stack.roi_layers[i] for i in indices]
        has_vol = any(getattr(l, 'is_volume', False) for l in layers)
        has_flat = any(not getattr(l, 'is_volume', False) for l in layers)
        if has_vol and has_flat:
            QMessageBox.information(
                self, "Merge",
                "Cannot merge 2D ROIs with 3D ROIs. Select only 2D ROIs, "
                "or only 3D ROIs from the same document.")
            return
        if has_vol:
            doc_ids = {id(l._doc) for l in layers}
            if len(doc_ids) != 1:
                QMessageBox.information(
                    self, "Merge",
                    "Cannot merge 3D ROIs across different documents.")
                return
        ok = self.layer_stack.merge_rois(indices)
        if ok is False:
            QMessageBox.information(self, "Merge", "Merge not supported for this selection.")
            return
        self.refresh()
        self.visibility_changed.emit()

    def _insert_roi_at(self, index):
        img = self.layer_stack.image_layer
        if img is None:
            return
        h, w = img.shape[:2]
        color = self.layer_stack.next_color()
        base = f"ROI {len(self.layer_stack.roi_layers) + 1}"
        name = generate_unique_roi_name(base, self.layer_stack.roi_layers)
        roi = ROILayer(name, w, h, color)
        self.layer_stack.insert_roi(index, roi)
        # Rebuild the rows now (as the file insert does): until then every
        # row below the insert points one ROI too early.
        self.refresh()
        self.visibility_changed.emit()

    def _insert_roi_from_file(self, index, fmt):
        import os
        from PySide6.QtWidgets import QFileDialog
        from montaris.core.rle import rle_encode
        img = self.layer_stack.image_layer
        if img is None:
            return
        h, w = img.shape[:2]
        if fmt == "roi":
            paths, _ = QFileDialog.getOpenFileNames(
                self, "Import ImageJ ROI(s)", "",
                "ImageJ ROI (*.roi);;All Files (*)",
            )
            if not paths:
                return
            from montaris.io.imagej_roi import read_imagej_roi, imagej_roi_to_mask
            for i, path in enumerate(paths):
                roi_dict = read_imagej_roi(path)
                mask = imagej_roi_to_mask(roi_dict, w, h)
                name = os.path.splitext(os.path.basename(path))[0]
                rle_bytes, rle_shape = rle_encode(mask)
                roi = ROILayer.__new__(ROILayer)
                roi.name = name
                roi._mask = None
                roi._rle_data = rle_bytes
                roi._mask_shape = rle_shape
                roi.color = ROI_COLORS[0]
                roi.opacity = 128
                roi.visible = True
                roi.fill_mode = "solid"
                roi._dirty_rect = None
                roi.offset_x = 0
                roi.offset_y = 0
                roi._cached_bbox = None
                roi._bbox_valid = False
                self.layer_stack.insert_roi(index + i, roi)
        elif fmt == "png":
            paths, _ = QFileDialog.getOpenFileNames(
                self, "Import PNG Mask(s)", "",
                "PNG (*.png);;All Files (*)",
            )
            if not paths:
                return
            from PIL import Image
            for i, path in enumerate(paths):
                pil_img = Image.open(path).convert('L')
                arr = np.array(pil_img)
                if arr.shape != (h, w):
                    arr = np.array(pil_img.resize((w, h), Image.NEAREST))
                mask = (arr > 0).astype(np.uint8) * 255
                rle_bytes, rle_shape = rle_encode(mask)
                name = os.path.splitext(os.path.basename(path))[0]
                roi = ROILayer.__new__(ROILayer)
                roi.name = name
                roi._mask = None
                roi._rle_data = rle_bytes
                roi._mask_shape = rle_shape
                roi.color = ROI_COLORS[0]
                roi.opacity = 128
                roi.visible = True
                roi.fill_mode = "solid"
                roi._dirty_rect = None
                roi.offset_x = 0
                roi.offset_y = 0
                roi._cached_bbox = None
                roi._bbox_valid = False
                self.layer_stack.insert_roi(index + i, roi)
        self.refresh()
        self.visibility_changed.emit()
        app = self.window()
        if hasattr(app, 'canvas'):
            app.canvas.refresh_overlays()

    def _rename_selected(self):
        row = self.list_widget.currentRow()
        item = self.list_widget.item(row)
        if not item or not (data := item.data(Qt.UserRole)) or data[0] != "roi":
            QMessageBox.information(self, "Rename", "Select an ROI to rename.")
            return
        roi = self.layer_stack.get_roi(data[1])
        if roi:
            name, ok = QInputDialog.getText(
                self, "Rename ROI", "Name:", text=roi.name
            )
            if ok and name:
                validated = generate_unique_roi_name(
                    name, self.layer_stack.roi_layers
                )
                roi.name = validated
                self.refresh()

    def _move_roi_to(self, current_index):
        """Move ROI to a specific position (B.22)."""
        n = len(self.layer_stack.roi_layers)
        pos, ok = QInputDialog.getInt(
            self, "Move ROI To", f"Position (1-{n}):",
            current_index + 1, 1, n,
        )
        if ok:
            target = pos - 1
            if target != current_index:
                self.layer_stack.reorder_roi(current_index, target)
                self.refresh()
                self.visibility_changed.emit()

    def _export_single_roi(self, roi_index, fmt):
        self._export_selected_rois(fmt, override_indices=[roi_index])

    def _export_selected_rois(self, fmt, override_indices=None):
        indices = override_indices or self._get_selected_roi_indices()
        if not indices:
            return
        import os
        from PySide6.QtWidgets import QFileDialog
        dir_path = QFileDialog.getExistingDirectory(self, "Export Selected ROIs to Directory")
        if not dir_path:
            return
        count = 0
        for idx in indices:
            roi = self.layer_stack.get_roi(idx)
            if roi is None:
                continue
            safe_name = roi.name.replace("/", "_").replace("\\", "_")
            if fmt == "imagej":
                from montaris.io.imagej_roi import mask_to_imagej_roi, write_imagej_roi
                roi_dict = mask_to_imagej_roi(roi.mask, roi.name)
                if roi_dict:
                    write_imagej_roi(roi_dict, os.path.join(dir_path, f"{safe_name}.roi"))
                    count += 1
            elif fmt == "png":
                from PIL import Image
                img = Image.fromarray(roi.mask)
                img.save(os.path.join(dir_path, f"{safe_name}.png"))
                count += 1
        # Show toast if app has one
        app = self.window()
        if hasattr(app, 'toast'):
            app.toast.show(f"Exported {count} ROI(s)", "success")

    def _change_color(self):
        """Open color palette dialog (B.12)."""
        row = self.list_widget.currentRow()
        item = self.list_widget.item(row)
        if item:
            data = item.data(Qt.UserRole)
            if data and data[0] == "roi":
                roi = self.layer_stack.get_roi(data[1])
                if roi:
                    dlg = ColorPaletteDialog(roi.color, self)
                    if dlg.exec() and dlg.selected_color:
                        roi.color = dlg.selected_color
                        self.refresh()
                        self.visibility_changed.emit()

    def _random_color(self):
        """Assign random color to selected ROI (B.11)."""
        row = self.list_widget.currentRow()
        item = self.list_widget.item(row)
        if item:
            data = item.data(Qt.UserRole)
            if data and data[0] == "roi":
                roi = self.layer_stack.get_roi(data[1])
                if roi:
                    roi.color = (
                        random.randint(50, 255),
                        random.randint(50, 255),
                        random.randint(50, 255),
                    )
                    self.refresh()
                    self.visibility_changed.emit()

    def _auto_color_contrast(self):
        """Reassign all ROI colours for maximum contrast between neighbours."""
        from montaris.core.roi_ops import auto_color_for_contrast
        rois = self.layer_stack.roi_layers
        if len(rois) < 2:
            return
        changes = auto_color_for_contrast(rois)
        if not changes:
            return
        # Push undo command
        app = self.window()
        if hasattr(app, 'undo_stack'):
            app.undo_stack.push(_AutoColorUndoCommand(changes))
        self.refresh()
        self.visibility_changed.emit()

    def _step_roi(self, direction):
        """Navigate to previous/next ROI."""
        app = self.window()
        if not hasattr(app, 'canvas'):
            return
        # Step through the list as shown: stack order, A-Z when sorted, and
        # only the listed (3D) ROIs while the 3D viewer is open.
        rows = []
        current = None
        for row in range(self.list_widget.count()):
            roi = self._roi_for_list_item(self.list_widget.item(row))
            if roi is not None:
                if roi is app.canvas._active_layer:
                    current = len(rows)
                rows.append((row, roi))
        if not rows:
            return
        target = 0 if current is None else (current + direction) % len(rows)
        row, roi = rows[target]
        app._on_layer_selected(roi)
        self.list_widget.setCurrentRow(row)

    def _toggle_overlay(self):
        """Toggle visibility of all ROI overlay items on the canvas."""
        app = self.window()
        if not hasattr(app, 'canvas'):
            return
        show = not self.overlay_btn.isChecked()
        for item in app.canvas._roi_items.values():
            item.setVisible(show)
        # Update button icon
        if _HAS_QTA:
            color = '#dcdcdc' if _theme.is_dark() else '#333'
            icon_name = 'fa6s.eye-slash' if not show else 'fa6s.eye'
            self.overlay_btn.setIcon(qta.icon(icon_name, color=color))

    def _toggle_all_visibility(self, checked):
        """Toggle all ROI visibility (B.14)."""
        for roi in self.layer_stack.roi_layers:
            roi.visible = checked
        self.refresh()
        self.visibility_changed.emit()
