import dataclasses
import sys
import os
import time
from datetime import datetime
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QDockWidget, QFileDialog,
    QStatusBar, QMessageBox, QProgressDialog, QDialog, QVBoxLayout, QTextEdit,
    QDialogButtonBox, QToolBar, QLabel, QSlider, QSpinBox, QHBoxLayout, QWidget, QPushButton,
    QComboBox, QInputDialog, QColorDialog, QFrame, QSizePolicy,
)
from PySide6.QtCore import Qt, QSettings, QRectF, QTimer, QEventLoop
from PySide6.QtGui import QAction, QActionGroup, QKeySequence, QPalette, QColor, QTransform, QShortcut, QIcon

from montaris.canvas import ImageCanvas, LARGE_IMAGE_PIXELS
from montaris.layers import LayerStack, ImageLayer, ROILayer, ROI_COLORS, generate_unique_roi_name, MontageDocument
from montaris.widgets.canvas_grid import CanvasGrid, GridSetupDialog
from montaris.widgets.layer_panel import LayerPanel
from montaris.widgets.tool_panel import ToolPanel
from montaris.widgets.properties_panel import PropertiesPanel
from montaris.widgets.display_panel import DisplayPanel
from montaris.widgets.adjustments_panel import AdjustmentsPanel
from montaris.widgets.minimap import MiniMap
from montaris.widgets.perf_monitor import PerfMonitor
from montaris.widgets.debug_console import DebugConsole
from montaris.core.undo import UndoStack
from montaris.core.adjustments import ImageAdjustments
from montaris.core.display_modes import DisplayCompositor, DisplayMode
from montaris.widgets.toast import ToastManager
from montaris.io.image_io import (
    load_image, load_image_stack, probe_tiff, load_volume, max_projection,
    tiff_channel_display,
)
from montaris.widgets.z_stack_dialog import ZStackImportDialog
from montaris.io.roi_io import save_roi_set, load_roi_set
from montaris.core.busy import busy_cursor, should_process_events
from montaris import theme as _theme
from montaris.widgets import AnimatedButton

try:
    import qtawesome as qta
    _HAS_QTA = True
except ImportError:
    _HAS_QTA = False


def _qta_icon(name):
    """Return a QtAwesome icon with theme-appropriate color, or None."""
    if _HAS_QTA:
        color = '#dcdcdc' if _theme.is_dark() else '#333'
        return qta.icon(name, color=color)
    return None


def apply_dark_theme(app):
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(53, 53, 53))
    palette.setColor(QPalette.WindowText, QColor(220, 220, 220))
    palette.setColor(QPalette.Base, QColor(35, 35, 35))
    palette.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
    palette.setColor(QPalette.ToolTipBase, QColor(25, 25, 25))
    palette.setColor(QPalette.ToolTipText, QColor(220, 220, 220))
    palette.setColor(QPalette.Text, QColor(220, 220, 220))
    palette.setColor(QPalette.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ButtonText, QColor(220, 220, 220))
    palette.setColor(QPalette.BrightText, QColor(255, 50, 50))
    palette.setColor(QPalette.Link, QColor(80, 140, 220))
    palette.setColor(QPalette.Highlight, QColor(80, 140, 220))
    palette.setColor(QPalette.HighlightedText, QColor(0, 0, 0))
    app.setPalette(palette)


def apply_light_theme(app):
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(240, 240, 240))
    palette.setColor(QPalette.WindowText, QColor(30, 30, 30))
    palette.setColor(QPalette.Base, QColor(255, 255, 255))
    palette.setColor(QPalette.AlternateBase, QColor(245, 245, 245))
    palette.setColor(QPalette.ToolTipBase, QColor(255, 255, 220))
    palette.setColor(QPalette.ToolTipText, QColor(0, 0, 0))
    palette.setColor(QPalette.Text, QColor(30, 30, 30))
    palette.setColor(QPalette.Button, QColor(240, 240, 240))
    palette.setColor(QPalette.ButtonText, QColor(30, 30, 30))
    palette.setColor(QPalette.BrightText, QColor(255, 0, 0))
    palette.setColor(QPalette.Link, QColor(42, 100, 200))
    palette.setColor(QPalette.Highlight, QColor(42, 100, 200))
    palette.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
    app.setPalette(palette)


def apply_system_theme(app):
    app.setStyle("WindowsVista")
    app.setPalette(app.style().standardPalette())


def _sanitize_roi_filename(name):
    """Sanitize an ROI name for use as a filename component.

    Replaces all characters that are illegal in Windows filenames:
    ``/ \\ : * ? " < > |``
    """
    import re
    return re.sub(r'[/\\:*?"<>|]', '_', name)


def _save_session_from_snapshots(session_dir, snapshots, meta, volume_labels=None):
    """Write ROI snapshots to a session folder (runs in background thread).

    Snapshots contain bbox-cropped masks ('crop' + 'bbox') to avoid holding
    full-resolution masks in memory.

    *volume_labels* is an optional ``(labels_3d, labels_meta)`` pair. When
    present, the labels volume is written as ``labels.tif`` + its sidecar so
    3D ROIs survive the save/restore round-trip alongside 2D ``.roi`` files.
    """
    import json as _json
    from montaris.io.imagej_roi import mask_to_imagej_roi, write_imagej_roi

    os.makedirs(session_dir, exist_ok=True)

    # Remove stale .roi files from previous save so deleted ROIs don't linger
    for existing in os.listdir(session_dir):
        if existing.lower().endswith('.roi'):
            try:
                os.remove(os.path.join(session_dir, existing))
            except OSError:
                pass
    # Also clear stale labels files so a doc that lost its labels_3d doesn't
    # leave a misleading volume behind on the next restore.
    for stale in ('labels.tif', 'labels.labels.json'):
        stale_path = os.path.join(session_dir, stale)
        if os.path.isfile(stale_path):
            try:
                os.remove(stale_path)
            except OSError:
                pass

    # Use indexed filenames to avoid collisions from sanitization
    roi_files = []
    for i, snap in enumerate(snapshots):
        name = snap['name']
        safe_name = _sanitize_roi_filename(name)
        filename = f"{i:04d}_{safe_name}.roi"
        # Pass crop directly — mask_to_imagej_roi slices mask[top:bottom, left:right]
        # so pass bbox=(0, h, 0, w) and let it use the crop as-is,
        # then fix up the coordinates with the real offset.
        bbox = snap['bbox']  # (y1, y2, x1, x2)
        crop = snap.get('crop')
        if crop is not None:
            # Crop-based: run contour tracing on the small crop, then offset
            roi_dict = mask_to_imagej_roi(crop, name, bbox=(0, crop.shape[0], 0, crop.shape[1]))
        else:
            # Full-mask fallback (used by tests / legacy callers)
            roi_dict = mask_to_imagej_roi(snap['mask'], name, bbox=bbox)
        if roi_dict is None:
            roi_files.append(None)
            continue
        # Shift coordinates from crop-local to full-mask space (crop path only)
        if crop is not None:
            y_off, _, x_off, _ = bbox
            roi_dict['top'] += y_off
            roi_dict['bottom'] += y_off
            roi_dict['left'] += x_off
            roi_dict['right'] += x_off
            if roi_dict.get('x_coords') is not None:
                roi_dict['x_coords'] = roi_dict['x_coords'] + x_off
                roi_dict['y_coords'] = roi_dict['y_coords'] + y_off
            if roi_dict.get('paths'):
                roi_dict['paths'] = [
                    [(x + x_off, y + y_off) for x, y in p]
                    for p in roi_dict['paths']
                ]
        write_imagej_roi(roi_dict, os.path.join(session_dir, filename))
        roi_files.append(filename)

    meta['roi_files'] = roi_files
    # Outlines along pixel edges (2.3.1+); older sessions are read the old way
    meta['roi_coordinate_space'] = 'pixel_edges'

    # ``volume_labels`` accepts two shapes:
    #   - legacy 2-tuple ``(labels_3d, labels_meta)`` for a single doc,
    #   - list of ``(doc_name, labels_3d, labels_meta)`` triples for
    #     multi-doc sessions.
    # Multi-doc writes one TIFF per labeled doc and records a manifest;
    # the single-doc path keeps writing ``labels.tif`` so older readers
    # still find it.
    if volume_labels:
        from montaris.io.volume_labels import save_volume_labels
        if (isinstance(volume_labels, tuple) and len(volume_labels) == 2
                and not isinstance(volume_labels[0], (list, tuple))):
            # Legacy single-doc form.
            labels_3d, labels_meta = volume_labels
            if labels_3d is not None and labels_meta:
                save_volume_labels(
                    os.path.join(session_dir, 'labels.tif'),
                    labels_3d, labels_meta,
                )
                meta['labels_file'] = 'labels.tif'
                meta['labels_shape'] = list(labels_3d.shape)
        else:
            manifest = []
            for i, entry in enumerate(volume_labels):
                doc_name, labels_3d, labels_meta = entry
                if labels_3d is None or not labels_meta:
                    continue
                safe = _sanitize_roi_filename(doc_name or f"doc_{i}")
                fname = f"labels_{i:02d}_{safe}.tif"
                save_volume_labels(
                    os.path.join(session_dir, fname), labels_3d, labels_meta,
                )
                manifest.append({
                    'doc_name': doc_name,
                    'file': fname,
                    'shape': list(labels_3d.shape),
                })
            if manifest:
                meta['volume_labels'] = manifest
                # Back-compat: also expose the first entry via the legacy
                # fields so older builds keep finding at least one volume.
                meta['labels_file'] = manifest[0]['file']
                meta['labels_shape'] = manifest[0]['shape']

    with open(os.path.join(session_dir, 'session.json'), 'w') as f:
        _json.dump(meta, f, indent=2)


class MontarisApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self._icon_registry = []  # (widget, icon_name) for theme refresh
        self.setWindowTitle("Montaris-X")
        screen = QApplication.primaryScreen()
        if screen:
            avail = screen.availableGeometry()
            w = min(1400, avail.width() - 20)
            h = min(900, avail.height() - 20)
            self.resize(w, h)
        else:
            self.resize(1400, 900)
        _logo = os.path.join(os.path.dirname(__file__), "assets", "logo.png")
        if os.path.exists(_logo):
            self.setWindowIcon(QIcon(_logo))

        # These are set properly by _setup_canvas → CanvasGrid
        self.layer_stack = None
        self.undo_stack = None
        self.canvas = None
        self._adjustments = None
        self._documents = []
        self._active_doc_index = -1

        self.active_tool = None
        self._compositor = DisplayCompositor()
        self._auto_overlap = False
        self._downsample_factor = 1
        self._student_session = False
        self._roi_import_path = None  # track where ROI ZIP was loaded from
        self._composite_mode = False
        self._session_dir = None  # current session folder path (reused on save)
        # Display Settings is collapsed by default; auto-expand it the first
        # time a multi-channel / z-sync batch is loaded so users see the
        # channel checkboxes without hunting for them.
        self._display_settings_auto_expanded = False

        self._icon_registry = []
        self._setup_canvas()
        self._setup_panels()
        self._setup_menus()
        self._setup_statusbar()

        self.toast = ToastManager(self)
        self._setup_toolbar()
        self.setAcceptDrops(True)

        # Tool shortcuts (H.15)
        QShortcut(QKeySequence("Ctrl+B"), self, lambda: self.tool_panel._select_tool('Brush'))
        QShortcut(QKeySequence("Ctrl+U"), self, lambda: self.tool_panel._select_tool('Bucket Fill'))

        self.settings = QSettings("Montaris", "Montaris-X")
        self._restore_state()

        # Set narrower right sidebar width
        QTimer.singleShot(0, self._apply_dock_widths)

        # Activate default tool after all setup (signals, statusbar, toolbar)
        self.tool_panel.activate_default_tool()

    # -- Drag-and-drop support ------------------------------------------
    _DROP_IMAGE_EXTS = {'.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp'}

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        image_paths = []
        zip_paths = []
        for url in urls:
            path = url.toLocalFile()
            if not path:
                continue
            ext = os.path.splitext(path)[1].lower()
            if ext in self._DROP_IMAGE_EXTS:
                image_paths.append(path)
            elif ext == '.zip':
                zip_paths.append(path)

        # Load images first so ROI import has a canvas to attach to
        if image_paths:
            self.open_image(image_paths)

        for zp in zip_paths:
            self.import_roi_zip(zp)

        if not image_paths and not zip_paths:
            self.toast.show("Unsupported file type", "warning")

    # ------------------------------------------------------------------

    def _setup_canvas(self):
        self._canvas_grid = CanvasGrid(self, self)
        self._canvas_grid.setup_grid(1, 1)
        cell = self._canvas_grid.active_cell
        # Point app-level refs at the first (and only) cell
        self.canvas = cell.canvas
        self.layer_stack = cell.layer_stack
        self.undo_stack = cell.undo_stack
        self.undo_stack.on_change = self._on_edit_recorded
        self._adjustments = cell.adjustments
        self._documents = cell.documents
        self._active_doc_index = cell.active_doc_index
        # Central area is a stack so the 3D viewer can replace the 2D canvas
        # in place. Index 0 holds the 2D canvas grid (wrapped with a Z slider
        # for z-stack documents); the 3D panel is added on demand at index 1
        # and removed on exit to release VRAM.
        from PySide6.QtWidgets import QStackedWidget, QWidget, QVBoxLayout
        self._central_stack = QStackedWidget(self)

        # Wrap the grid so we can stack a Z-slider bar underneath when a
        # z-stack document is active. Hidden by default; surfaces on demand.
        canvas_wrapper = QWidget(self)
        cw_layout = QVBoxLayout(canvas_wrapper)
        cw_layout.setContentsMargins(0, 0, 0, 0)
        cw_layout.setSpacing(0)
        cw_layout.addWidget(self._canvas_grid, 1)
        self._build_z_slider_bar(canvas_wrapper, cw_layout)
        self._central_stack.addWidget(canvas_wrapper)

        self._view3d_panel = None
        self._view3d_saved_state = None
        self.setCentralWidget(self._central_stack)

    def _build_z_slider_bar(self, parent, layout):
        """Thin bar below the 2D canvas with a Z-slice slider for z-stacks.

        Hidden whenever the active document has no volume_data. Moving the
        slider updates ``doc.active_z`` so VolumeROILayer overlays show the
        right slice, and refreshes the canvas overlays so the new slice
        renders immediately.
        """
        from PySide6.QtWidgets import QWidget, QHBoxLayout, QLabel, QSlider
        self._z_bar = QWidget(parent)
        bar_row = QHBoxLayout(self._z_bar)
        bar_row.setContentsMargins(6, 2, 6, 2)
        bar_row.setSpacing(6)
        bar_row.addWidget(QLabel("Z:"))
        self._z_slider = QSlider(Qt.Horizontal)
        self._z_slider.setRange(0, 0)
        self._z_slider.valueChanged.connect(self._on_z_slider_changed)
        bar_row.addWidget(self._z_slider, 1)
        self._z_label = QLabel("—")
        self._z_label.setStyleSheet("color: #888; padding: 0 4px;")
        self._z_label.setMinimumWidth(60)
        bar_row.addWidget(self._z_label)
        self._z_bar.setVisible(False)
        layout.addWidget(self._z_bar, 0)

    def _on_z_slider_changed(self, val):
        """Route Z-slider changes into the active document's 2D image + overlays.

        Swaps ``doc.image_layer.data`` to the z'th plane of ``volume_data`` so
        scrolling the slider actually scans through the stack. Rotate/flip are
        baked into ``volume_data`` at load time, so only the on-the-fly
        downsample is applied here.

        When the active doc belongs to a z-sync group (several TIFFs loaded
        together as one channel each), every sibling doc is scrubbed to the
        same Z so composite view stays aligned.
        """
        doc = self._active_document()
        vol = getattr(doc, 'volume_data', None) if doc is not None else None
        if doc is None or vol is None or vol.ndim != 3:
            return
        group_docs = self._z_group_docs(doc)
        max_z = min(d.volume_data.shape[0] for d in group_docs) - 1
        z = max(0, min(max_z, int(val)))
        self._z_label.setText(f"{z + 1} / {max_z + 1}")
        for d in group_docs:
            d.active_z = z
            plane = d.volume_data[z]
            ds = int(d.downsample_factor or 1)
            if ds > 1:
                plane = plane[::ds, ::ds]
            # Keep image_layer.data a contiguous array — downstream adjustment /
            # minimap / canvas refresh paths assume writeable ndarrays, and a
            # non-contiguous view here triggers subtle colormap artifacts.
            d.image_layer.data = np.ascontiguousarray(plane)
            if d is not doc:
                # Its saved contrast pivot belongs to the old plane.
                d.adjustments.pop('_pivot', None)
        # Smart Auto / Quick Boost and the contrast pivot measure the new
        # plane before it is drawn (in either view).
        self.adjustments_panel.set_image_data(self._adjustment_source(doc.image_layer))
        if self._composite_mode:
            self._refresh_composite()
        else:
            self.canvas.refresh_image()
            self.minimap.set_image(doc.image_layer.data)
        # VolumeROILayer caches bbox per slice; the active slice just changed
        # so every volume-backed ROI in any affected doc needs its bbox
        # recomputed before redraw.
        affected = set(id(d) for d in group_docs)
        for roi in self.layer_stack.roi_layers:
            if getattr(roi, 'is_volume', False) and id(getattr(roi, '_doc', None)) in affected:
                roi.invalidate_bbox()
        self.canvas.refresh_overlays()

    def _z_group_docs(self, doc):
        """Return every doc that should scrub Z in lockstep with ``doc``.

        Docs with a non-``None`` ``z_sync_group`` scrub together; everything
        else scrubs alone.
        """
        gid = getattr(doc, 'z_sync_group', None)
        if gid is None:
            return [doc]
        return [
            d for d in self._documents
            if getattr(d, 'z_sync_group', None) == gid
            and getattr(d, 'volume_data', None) is not None
            and d.volume_data.ndim == 3
        ] or [doc]

    def _active_document(self):
        """Currently-focused document, or None if the active cell is empty."""
        if not self._documents:
            return None
        idx = self._active_doc_index
        if 0 <= idx < len(self._documents):
            return self._documents[idx]
        return self._documents[0]

    def _update_z_slider_visibility(self):
        """Show the Z slider iff the active doc is a z-stack.

        For z-sync groups, the slider range follows the shortest stack in the
        group so no doc is ever asked for a slice it doesn't have.
        """
        doc = self._active_document()
        vol = getattr(doc, 'volume_data', None) if doc is not None else None
        if vol is None or vol.ndim != 3:
            self._z_bar.setVisible(False)
            return
        group_docs = self._z_group_docs(doc)
        n = min(d.volume_data.shape[0] for d in group_docs)
        self._z_bar.setVisible(True)
        # block signals so setting the range doesn't trigger a redraw pass
        self._z_slider.blockSignals(True)
        self._z_slider.setRange(0, n - 1)
        self._z_slider.setValue(int(getattr(doc, 'active_z', 0)))
        self._z_slider.blockSignals(False)
        self._z_label.setText(f"{int(doc.active_z) + 1} / {n}")

    def _setup_panels(self):
        # Layer panel
        self.layer_panel = LayerPanel(self.layer_stack, self)
        layer_dock = QDockWidget("Layers", self)
        layer_dock.setObjectName("LayersDock")
        layer_dock.setWidget(self.layer_panel)
        self.addDockWidget(Qt.RightDockWidgetArea, layer_dock)
        self._layer_dock = layer_dock

        # Tool panel — header is inside ToolPanel, hide dock title bar
        self.tool_panel = ToolPanel(self, self)
        tool_dock = QDockWidget("Tools", self)
        tool_dock.setObjectName("ToolsDock")
        tool_dock.setTitleBarWidget(QWidget())  # hide dock title
        tool_dock.setWidget(self.tool_panel)
        self.addDockWidget(Qt.LeftDockWidgetArea, tool_dock)
        self._tool_dock = tool_dock

        # Styled section title bar for right-side docks
        self._themed_labels = []  # track for theme refresh

        def _section_title(text):
            lbl = QLabel(f"  {text}")
            lbl.setFixedHeight(26)
            lbl.setStyleSheet(_theme.section_header_style())
            self._themed_labels.append(lbl)
            return lbl

        # Combined right-side panel with collapsible sections
        self.properties_panel = PropertiesPanel(self, self)
        self.display_panel = DisplayPanel(self)
        self.adjustments_panel = AdjustmentsPanel(self)

        self.display_panel.mode_changed.connect(self._on_display_mode_changed)
        self.display_panel.channels_changed.connect(self._on_channels_changed)
        self.display_panel.composite_toggled.connect(self._on_composite_toggled)
        self.adjustments_panel.adjustments_changed.connect(self._on_adjustments_changed)

        self._collapsible_headers = []  # track for theme refresh
        right_combined = QWidget()
        right_lay = QVBoxLayout(right_combined)
        right_lay.setContentsMargins(0, 0, 0, 0)
        right_lay.setSpacing(0)

        for title, panel, collapsed in [
            ("ROI Properties", self.properties_panel, False),
            ("Display Settings", self.display_panel, True),
            ("Image Adjustments", self.adjustments_panel, False),
        ]:
            header = QPushButton(f"\u25BC  {title}")
            header.setFixedHeight(26)
            header.setStyleSheet(_theme.collapsible_header_style())
            panel.setVisible(not collapsed)
            if collapsed:
                header.setText(f"\u25B6  {title}")

            def _make_toggle(h, p, t):
                def toggle():
                    vis = not p.isVisible()
                    p.setVisible(vis)
                    h.setText(f"\u25BC  {t}" if vis else f"\u25B6  {t}")
                return toggle

            header.clicked.connect(_make_toggle(header, panel, title))
            self._collapsible_headers.append(header)
            right_lay.addWidget(header)
            right_lay.addWidget(panel)
            if title == "Display Settings":
                # Stash so the first multi-channel load can auto-expand it.
                self._display_settings_header = header
                self._display_settings_panel = panel
                self._display_settings_title = title

        right_lay.addStretch()

        combined_dock = QDockWidget("Details", self)
        combined_dock.setObjectName("DetailsDock")
        combined_dock.setTitleBarWidget(QWidget())  # hide dock title — sections have own headers
        combined_dock.setWidget(right_combined)
        self.addDockWidget(Qt.RightDockWidgetArea, combined_dock)
        self._details_dock = combined_dock

        # Minimap (Phase 6)
        self.minimap = MiniMap(self)
        minimap_dock = QDockWidget("Mini Map", self)
        minimap_dock.setObjectName("MiniMapDock")
        minimap_dock.setWidget(self.minimap)
        self.addDockWidget(Qt.LeftDockWidgetArea, minimap_dock)
        self.minimap.pan_requested.connect(self._on_minimap_pan)
        self._minimap_dock = minimap_dock

        # Performance monitor (Phase 6)
        self.perf_monitor = PerfMonitor(self)
        perf_dock = QDockWidget("Performance", self)
        perf_dock.setObjectName("PerformanceDock")
        perf_dock.setWidget(self.perf_monitor)
        self.addDockWidget(Qt.LeftDockWidgetArea, perf_dock)
        perf_dock.setVisible(False)
        self._perf_dock = perf_dock

        # Debug console (Phase 6)
        self.debug_console = DebugConsole(self, self)
        debug_dock = QDockWidget("Debug Console", self)
        debug_dock.setObjectName("DebugConsoleDock")
        debug_dock.setWidget(self.debug_console)
        self.addDockWidget(Qt.BottomDockWidgetArea, debug_dock)
        debug_dock.setVisible(False)
        self._debug_dock = debug_dock

        # Wire selection model + canvas signals (reconnected on cell switch)
        self.layer_panel.set_selection_model(self.canvas._selection)
        self._connect_canvas_signals()

        # Collapsed left toolbar (hidden by default)
        self._left_toolbar = QToolBar("Toolbox", self)
        self._left_toolbar.setObjectName("LeftToolBar")
        self._left_toolbar.setOrientation(Qt.Vertical)
        self._left_toolbar.setMovable(False)
        from PySide6.QtCore import QSize
        self._left_toolbar.setIconSize(QSize(28, 28))
        self._left_toolbar.setStyleSheet(_theme.collapsed_toolbar_style())
        self.addToolBar(Qt.LeftToolBarArea, self._left_toolbar)
        self._left_toolbar.setVisible(False)
        self._left_collapsed = False

        from montaris.widgets.tool_panel import TOOL_ICONS, _QTA_ICONS, _tool_icon
        _expand_ico = _qta_icon('fa6s.up-right-and-down-left-from-center')
        self._left_expand_act = QAction("Expand") if not _expand_ico else QAction(_expand_ico, "", self)
        self._left_expand_act.setToolTip("Expand Toolbox (Ctrl+[)")
        self._left_expand_act.triggered.connect(self._toggle_left_sidebar)
        self._left_toolbar.addAction(self._left_expand_act)
        self._left_toolbar.addSeparator()

        self._left_tool_actions = {}
        from montaris.tools import TOOL_REGISTRY
        for name, (module, cls_name, shortcut, category) in TOOL_REGISTRY.items():
            qicon = _tool_icon(name)
            if qicon:
                act = QAction(qicon, "", self)
            else:
                icon = TOOL_ICONS.get(name, shortcut)
                act = QAction(f"{icon}", self)
            act.setToolTip(f"{name} [{shortcut}]")
            act.setCheckable(True)
            act.triggered.connect(lambda checked, t=name: self.tool_panel._select_tool(t))
            self._left_toolbar.addAction(act)
            self._left_tool_actions[name] = act

        # Collapsed right toolbar (hidden by default)
        self._right_toolbar = QToolBar("Layers & Properties", self)
        self._right_toolbar.setObjectName("RightToolBar")
        self._right_toolbar.setOrientation(Qt.Vertical)
        self._right_toolbar.setMovable(False)
        self._right_toolbar.setIconSize(QSize(28, 28))
        self._right_toolbar.setStyleSheet(_theme.collapsed_toolbar_style())
        self.addToolBar(Qt.RightToolBarArea, self._right_toolbar)
        self._right_toolbar.setVisible(False)
        self._right_collapsed = False

        _expand_left_ico = _qta_icon('fa6s.up-right-and-down-left-from-center')
        self._right_expand_act = QAction("Expand") if not _expand_left_ico else QAction(_expand_left_ico, "", self)
        self._right_expand_act.setToolTip("Expand Layers & Properties (Ctrl+])")
        self._right_expand_act.triggered.connect(self._toggle_right_sidebar)
        self._right_toolbar.addAction(self._right_expand_act)
        self._icon_registry.append((self._right_expand_act, 'fa6s.up-right-and-down-left-from-center'))

        self._right_toolbar.addSeparator()

        # Quick-access actions for collapsed right sidebar (icon-only)
        _rt_actions = [
            ('fa6s.plus',                  "Add ROI",             lambda: self._on_roi_added()),
            ('fa6s.trash-can',             "Delete Active ROI",   lambda: self.clear_active_roi()),
            ('fa6s.eye',                   "Toggle Visibility",   lambda: self._toggle_active_visibility()),
            ('fa6s.layer-group',           "Layers",              lambda: self._expand_right_to_layers()),
            ('fa6s.sliders',               "ROI Properties",      lambda: self._expand_right_to_details()),
            None,  # separator
            ('fa6s.magnifying-glass-plus', "Zoom In (Ctrl+=)",    lambda: self.canvas.zoom_in()),
            ('fa6s.magnifying-glass-minus',"Zoom Out (Ctrl+-)",   lambda: self.canvas.zoom_out()),
            ('fa6s.expand',                "Fit to Window (Ctrl+0)", lambda: self.canvas.fit_to_window()),
            ('fa6s.magnifying-glass',      "Reset Zoom 1:1 (Ctrl+1)", lambda: self.canvas.reset_zoom()),
        ]
        for entry in _rt_actions:
            if entry is None:
                self._right_toolbar.addSeparator()
                continue
            icon_name, tooltip, callback = entry
            act = self._icon_act(icon_name, "")
            act.setToolTip(tooltip)
            act.triggered.connect(callback)
            self._right_toolbar.addAction(act)

        # Full-width clickable header bar for right sidebar
        _collapse_right_ico = _qta_icon('fa6s.down-left-and-up-right-to-center')
        if _collapse_right_ico:
            self._right_collapse_btn = QPushButton(_collapse_right_ico, " Layers && Properties")
        else:
            self._right_collapse_btn = QPushButton("Layers && Properties  \u25b6")
        self._right_collapse_btn.setFixedHeight(26)
        self._right_collapse_btn.setToolTip("Collapse sidebar (Ctrl+])")
        self._right_collapse_btn.setStyleSheet(_theme.collapse_btn_style())
        self._right_collapse_btn.clicked.connect(self._toggle_right_sidebar)
        right_header = QWidget()
        right_header_lay = QHBoxLayout(right_header)
        right_header_lay.setContentsMargins(2, 2, 2, 0)
        right_header_lay.addWidget(self._right_collapse_btn)
        self._layer_dock.setTitleBarWidget(right_header)

        # Connections (lambdas resolve self.canvas at call time for grid switching)
        self.tool_panel.collapse_requested.connect(self._toggle_left_sidebar)
        self.tool_panel.tool_changed.connect(self._on_tool_changed)
        self.tool_panel.open_montage_requested.connect(self.open_image)
        self.tool_panel.import_roi_zip_requested.connect(self.import_roi_zip)
        self.tool_panel.export_roi_zip_requested.connect(self.export_all_rois_zip)
        self.tool_panel.load_instructions_requested.connect(self.load_instructions_file)
        self.tool_panel.view_instructions_requested.connect(self._view_instructions)
        self.tool_panel.fit_to_window_requested.connect(lambda: self.canvas.fit_to_window())
        self.layer_panel.selection_changed.connect(self._on_layer_selected)
        self.layer_panel.visibility_changed.connect(self._on_layers_changed)
        self.layer_panel.roi_visibility_toggled.connect(self._on_roi_visibility_toggled)
        self.layer_panel.roi_added.connect(self._on_roi_added)
        self.layer_panel.roi_removed.connect(self._on_roi_removed)
        self.layer_panel.all_cleared.connect(self._on_all_cleared)
        self.layer_panel.convert_to_labels_requested.connect(
            self.convert_image_to_label_layers
        )

        # Grid cell switching
        self._canvas_grid.active_cell_changed.connect(self._on_active_cell_changed)

    def _icon_act(self, icon_name, text, parent=None):
        """Create a QAction with a themed icon and register it for refresh."""
        _ico = _qta_icon(icon_name)
        act = QAction(text, parent or self) if not _ico else QAction(_ico, text, parent or self)
        self._icon_registry.append((act, icon_name))
        return act

    def _setup_menus(self):
        menubar = self.menuBar()

        # File
        file_menu = menubar.addMenu("&File")

        open_act = self._icon_act('fa6s.folder-open', "&Open Image(s)...")
        open_act.setShortcut(QKeySequence.Open)
        open_act.triggered.connect(self.open_image)
        file_menu.addAction(open_act)

        close_img_act = self._icon_act('fa6s.xmark', "&Close Image(s)")
        close_img_act.setShortcut(QKeySequence("Ctrl+W"))
        close_img_act.triggered.connect(self.close_image)
        file_menu.addAction(close_img_act)

        file_menu.addSeparator()

        load_roi_act = self._icon_act('fa6s.box-open', "Load &ROI Set (.npz)...")
        load_roi_act.setShortcut(QKeySequence("Ctrl+Shift+O"))
        load_roi_act.triggered.connect(self.load_rois)
        file_menu.addAction(load_roi_act)

        save_roi_act = self._icon_act('fa6s.floppy-disk', "&Save ROI Set (.npz)...")
        save_roi_act.setShortcut(QKeySequence.Save)
        save_roi_act.triggered.connect(self.save_rois)
        file_menu.addAction(save_roi_act)

        save_all_act = self._icon_act('fa6s.layer-group', "Save &All Grid Sessions")
        save_all_act.setShortcut(QKeySequence("Ctrl+Alt+S"))
        save_all_act.triggered.connect(self.save_all_grid_sessions)
        file_menu.addAction(save_all_act)

        file_menu.addSeparator()

        # Import submenu
        import_menu = file_menu.addMenu("Import")
        _ico = _qta_icon('fa6s.file-import')
        if _ico:
            import_menu.setIcon(_ico)
        self._icon_registry.append((import_menu, 'fa6s.file-import'))

        import_ij_act = self._icon_act('fa6s.file', "ROI from .roi File(s)...")
        import_ij_act.triggered.connect(self.import_imagej_roi)
        import_menu.addAction(import_ij_act)

        import_png_act = self._icon_act('fa6s.file-image', "ROI from PNG Mask(s)...")
        import_png_act.triggered.connect(self.import_png_masks)
        import_menu.addAction(import_png_act)

        import_zip_act = self._icon_act('fa6s.file-zipper', "ROI from ZIP (.roi + .png)...")
        import_zip_act.triggered.connect(self.import_roi_zip)
        import_menu.addAction(import_zip_act)

        import_labels_act = self._icon_act('fa6s.cube', "3D ROIs from labels TIFF...")
        import_labels_act.triggered.connect(self.import_volume_labels)
        import_menu.addAction(import_labels_act)

        # Export submenu
        export_menu = file_menu.addMenu("Export")
        _ico = _qta_icon('fa6s.file-export')
        if _ico:
            export_menu.setIcon(_ico)
        self._icon_registry.append((export_menu, 'fa6s.file-export'))

        export_ij_single_act = self._icon_act('fa6s.file-arrow-down', "Active ROI as .roi...")
        export_ij_single_act.triggered.connect(self.export_active_imagej_roi)
        export_menu.addAction(export_ij_single_act)

        export_ij_act = self._icon_act('fa6s.copy', "All ROIs as .roi Files...")
        export_ij_act.triggered.connect(self.export_imagej_rois)
        export_menu.addAction(export_ij_act)

        export_act = self._icon_act('fa6s.image', "All ROIs as PNG Mask(s)...")
        export_act.setShortcut(QKeySequence("Ctrl+E"))
        export_act.triggered.connect(self.export_roi_png)
        export_menu.addAction(export_act)

        export_menu.addSeparator()

        export_zip_act = self._icon_act('fa6s.file-zipper', "All ROIs as ZIP (.roi)...")
        export_zip_act.triggered.connect(self.export_all_rois_zip)
        export_menu.addAction(export_zip_act)

        batch_export_act = self._icon_act('fa6s.boxes-stacked', "Batch Export (choose format)...")
        batch_export_act.triggered.connect(self.batch_export_rois)
        export_menu.addAction(batch_export_act)

        export_menu.addSeparator()
        export_all_grid_act = self._icon_act('fa6s.table-cells', "All Grid Cells as ZIP...")
        export_all_grid_act.setShortcut(QKeySequence("Ctrl+Alt+E"))
        export_all_grid_act.triggered.connect(self.export_all_grid_zips)
        export_menu.addAction(export_all_grid_act)

        export_menu.addSeparator()
        export_labels_act = self._icon_act('fa6s.cube', "3D ROIs as labels TIFF...")
        export_labels_act.triggered.connect(self.export_volume_labels)
        export_menu.addAction(export_labels_act)

        flatten_labels_act = self._icon_act('fa6s.layer-group', "Flatten 3D ROIs to 2D...")
        flatten_labels_act.triggered.connect(self.flatten_volume_labels_to_2d)
        export_menu.addAction(flatten_labels_act)

        file_menu.addSeparator()

        # Load instructions
        load_instr_act = self._icon_act('fa6s.list-check', "Load Instructions...")
        load_instr_act.triggered.connect(self.load_instructions_file)
        file_menu.addAction(load_instr_act)

        view_instr_act = self._icon_act('fa6s.eye', "View Instructions...")
        view_instr_act.triggered.connect(self._view_instructions)
        file_menu.addAction(view_instr_act)

        file_menu.addSeparator()

        restore_session_act = self._icon_act('fa6s.clock-rotate-left', "Restore from Session...")
        restore_session_act.triggered.connect(self.restore_from_session)
        file_menu.addAction(restore_session_act)

        file_menu.addSeparator()

        quit_act = self._icon_act('fa6s.right-from-bracket', "&Quit")
        quit_act.setShortcut(QKeySequence("Ctrl+Q"))
        quit_act.triggered.connect(self.close)
        file_menu.addAction(quit_act)

        # Edit
        edit_menu = menubar.addMenu("&Edit")

        undo_act = self._icon_act('fa6s.rotate-left', "&Undo")
        undo_act.setShortcut(QKeySequence.Undo)
        undo_act.triggered.connect(self.undo)
        edit_menu.addAction(undo_act)

        redo_act = self._icon_act('fa6s.rotate-right', "&Redo")
        # Both keys on every platform, bound once: the platform's standard
        # Redo key is Ctrl+Shift+Z on Linux and Ctrl+Y on Windows, and a
        # second binding of the same key makes Qt run neither.
        redo_act.setShortcuts([QKeySequence("Ctrl+Shift+Z"), QKeySequence("Ctrl+Y")])
        redo_act.triggered.connect(self.redo)
        edit_menu.addAction(redo_act)

        # Per-ROI undo (Phase 4E)
        layer_undo_act = self._icon_act('fa6s.layer-group', "Layer &Undo")
        layer_undo_act.setShortcut(QKeySequence("Ctrl+Alt+Z"))
        layer_undo_act.triggered.connect(self.layer_undo)
        edit_menu.addAction(layer_undo_act)

        layer_redo_act = self._icon_act('fa6s.layer-group', "Layer R&edo")
        layer_redo_act.setShortcut(QKeySequence("Ctrl+Alt+Y"))
        layer_redo_act.triggered.connect(self.layer_redo)
        edit_menu.addAction(layer_redo_act)

        edit_menu.addSeparator()

        clear_act = self._icon_act('fa6s.trash-can', "&Delete Active ROI")
        clear_act.setShortcut(QKeySequence.Delete)
        clear_act.triggered.connect(self.clear_active_roi)
        edit_menu.addAction(clear_act)

        # Fix overlaps (Phase 4D)
        edit_menu.addSeparator()
        fix_overlaps_act = self._icon_act('fa6s.object-ungroup', "Fix &Overlaps (Later Wins)")
        fix_overlaps_act.triggered.connect(lambda: self.fix_overlaps("later_wins"))
        edit_menu.addAction(fix_overlaps_act)

        fix_overlaps_early_act = self._icon_act('fa6s.object-ungroup', "Fix Overlaps (&Earlier Wins)")
        fix_overlaps_early_act.triggered.connect(lambda: self.fix_overlaps("earlier_wins"))
        edit_menu.addAction(fix_overlaps_early_act)

        self._auto_overlap_act = self._icon_act('fa6s.wand-magic-sparkles', "Auto Overlap Fix")
        self._auto_overlap_act.setCheckable(True)
        self._auto_overlap_act.setChecked(False)
        self._auto_overlap_act.toggled.connect(self._toggle_auto_overlap)
        edit_menu.addAction(self._auto_overlap_act)

        edit_menu.addSeparator()

        select_all_act = self._icon_act('fa6s.object-group', "Select &All ROIs")
        select_all_act.setShortcut(QKeySequence("Ctrl+A"))
        select_all_act.triggered.connect(self._select_all_rois)
        edit_menu.addAction(select_all_act)

        edit_menu.addSeparator()
        auto_fit_act = self._icon_act('fa6s.up-down-left-right', "Auto-&Fit OOB ROIs")
        auto_fit_act.triggered.connect(self._auto_fit_rois)
        edit_menu.addAction(auto_fit_act)

        # View
        view_menu = menubar.addMenu("&View")

        fit_act = self._icon_act('fa6s.expand', "&Fit to Window")
        fit_act.setShortcut(QKeySequence("Ctrl+0"))
        fit_act.triggered.connect(lambda: self.canvas.fit_to_window())
        view_menu.addAction(fit_act)

        reset_act = self._icon_act('fa6s.magnifying-glass', "&Reset Zoom (1:1)")
        reset_act.setShortcut(QKeySequence("Ctrl+1"))
        reset_act.triggered.connect(lambda: self.canvas.reset_zoom())
        view_menu.addAction(reset_act)

        zoom_in_act = self._icon_act('fa6s.magnifying-glass-plus', "Zoom &In")
        zoom_in_act.setShortcut(QKeySequence("Ctrl+="))
        zoom_in_act.triggered.connect(lambda: self.canvas.zoom_in())
        view_menu.addAction(zoom_in_act)

        zoom_out_act = self._icon_act('fa6s.magnifying-glass-minus', "Zoom &Out")
        zoom_out_act.setShortcut(QKeySequence("Ctrl+-"))
        zoom_out_act.triggered.connect(lambda: self.canvas.zoom_out())
        view_menu.addAction(zoom_out_act)

        view_menu.addSeparator()

        # Flip/Rotate (Phase 2D)
        flip_h_act = self._icon_act('fa6s.left-right', "Flip &Horizontal")
        flip_h_act.setShortcut(QKeySequence("Ctrl+H"))
        flip_h_act.triggered.connect(self.flip_horizontal)
        view_menu.addAction(flip_h_act)

        rotate_act = self._icon_act('fa6s.rotate', "Rotate &90 CW")
        rotate_act.setShortcut(QKeySequence("Ctrl+R"))
        rotate_act.triggered.connect(self.rotate_90)
        view_menu.addAction(rotate_act)

        view_menu.addSeparator()

        # Flip/Rotate on load (E.21, E.22)
        view_menu.addSeparator()
        self._flip_on_load_act = self._icon_act('fa6s.left-right', "Flip on Load")
        self._flip_on_load_act.setCheckable(True)
        view_menu.addAction(self._flip_on_load_act)

        self._rotate_on_load_act = self._icon_act('fa6s.rotate', "Rotate on Load")
        self._rotate_on_load_act.setCheckable(True)
        view_menu.addAction(self._rotate_on_load_act)

        view_menu.addSeparator()

        # Sidebar toggles
        collapse_left_act = self._icon_act('fa6s.angles-left', "Collapse &Left Sidebar")
        collapse_left_act.setShortcut(QKeySequence("Ctrl+["))
        collapse_left_act.triggered.connect(self._toggle_left_sidebar)
        view_menu.addAction(collapse_left_act)

        collapse_right_act = self._icon_act('fa6s.angles-right', "Collapse &Right Sidebar")
        collapse_right_act.setShortcut(QKeySequence("Ctrl+]"))
        collapse_right_act.triggered.connect(self._toggle_right_sidebar)
        view_menu.addAction(collapse_right_act)

        view_menu.addSeparator()

        # Canvas grid layout
        grid_act = self._icon_act('fa6s.table-cells', "&Grid Layout...")
        grid_act.triggered.connect(self._show_grid_dialog)
        view_menu.addAction(grid_act)

        maximize_cell_act = self._icon_act('fa6s.expand', "Ma&ximize Cell")
        maximize_cell_act.setShortcut(QKeySequence("Ctrl+Shift+M"))
        maximize_cell_act.triggered.connect(
            lambda: self._canvas_grid.toggle_maximize())
        view_menu.addAction(maximize_cell_act)

        view_menu.addSeparator()

        # JIT acceleration toggle
        self._accel_act = self._icon_act('fa6s.bolt', "&JIT Acceleration (Numba)")
        self._accel_act.setCheckable(True)
        self._accel_act.triggered.connect(self._toggle_accel)
        view_menu.addAction(self._accel_act)

        view_menu.addSeparator()

        # Dock toggles
        for dock, icon_name in [
            (self._details_dock, 'fa6s.sliders'),
            (self._minimap_dock, 'fa6s.map'),
            (self._perf_dock, 'fa6s.gauge-high'),
            (self._debug_dock, 'fa6s.terminal'),
        ]:
            act = dock.toggleViewAction()
            _ico = _qta_icon(icon_name)
            if _ico:
                act.setIcon(_ico)
            self._icon_registry.append((act, icon_name))
            view_menu.addAction(act)

        # Settings menu
        settings_menu = menubar.addMenu("&Settings")

        # Theme submenu
        theme_menu = settings_menu.addMenu("Theme")
        _ico = _qta_icon('fa6s.palette')
        if _ico:
            theme_menu.setIcon(_ico)
        self._icon_registry.append((theme_menu, 'fa6s.palette'))
        self._theme_group = QActionGroup(self)
        self._theme_group.setExclusive(True)
        _theme_icons = {"dark": 'fa6s.moon', "light": 'fa6s.sun', "system": 'fa6s.desktop'}
        for key, label in [("dark", "Dark"), ("light", "Light"), ("system", "System")]:
            act = self._icon_act(_theme_icons[key], label)
            act.setCheckable(True)
            act.setData(key)
            self._theme_group.addAction(act)
            theme_menu.addAction(act)
        self._theme_group.triggered.connect(self._on_theme_changed)

        settings_menu.addSeparator()

        self._student_session_act = self._icon_act('fa6s.user-graduate', "Student Session")
        self._student_session_act.setCheckable(True)
        self._student_session_act.setChecked(False)
        self._student_session_act.setToolTip(
            "Export ROIs to the same folder they were loaded from, prefixed with adj_")
        self._student_session_act.toggled.connect(self._on_student_session_toggled)
        settings_menu.addAction(self._student_session_act)

        self._save_progress_act = self._icon_act('fa6s.floppy-disk', "Save Progress")
        self._save_progress_act.setCheckable(True)
        self._save_progress_act.setChecked(False)
        self._save_progress_act.setToolTip("Enable/disable session save progress")
        self._save_progress_act.toggled.connect(self._on_save_progress_toggled)
        settings_menu.addAction(self._save_progress_act)

        # Help menu
        help_menu = menubar.addMenu("&Help")
        guide_act = self._icon_act('fa6s.circle-question', "User &Guide")
        guide_act.setShortcut(QKeySequence("F1"))
        guide_act.triggered.connect(self._show_help)
        help_menu.addAction(guide_act)
        diag_act = self._icon_act('fa6s.stethoscope', "Export &Diagnostics...")
        diag_act.triggered.connect(self._export_diagnostics)
        help_menu.addAction(diag_act)

        help_menu.addSeparator()
        about_act = self._icon_act('fa6s.circle-info', "&About Montaris-X")
        about_act.triggered.connect(self._show_about)
        help_menu.addAction(about_act)

        # Screenshot button pinned to the right end of the menu bar
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        menubar.setCornerWidget(spacer, Qt.TopLeftCorner)  # push button right

        _ss_ico = _qta_icon('fa6s.camera')
        ss_btn = QPushButton(_ss_ico, " Screenshot") if _ss_ico else QPushButton("\U0001F4F7 Screenshot")
        ss_btn.setToolTip("Save full app screenshot (Ctrl+Shift+P)")
        ss_btn.setFlat(True)
        ss_btn.setStyleSheet(_theme.screenshot_btn_style())
        ss_btn.clicked.connect(self._take_app_screenshot)
        self._ss_btn = ss_btn
        self._icon_registry.append((ss_btn, 'fa6s.camera'))
        menubar.setCornerWidget(ss_btn, Qt.TopRightCorner)

    def _setup_statusbar(self):
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)
        # Student Session indicator
        self._student_label = QLabel("")
        self._student_label.setStyleSheet(_theme.student_label_style())
        self._student_label.setVisible(False)
        self.statusbar.addPermanentWidget(self._student_label)
        # Tool status widget (G.14)
        self._tool_status_label = QLabel("Tool: Hand")
        self._tool_status_label.setStyleSheet(_theme.status_label_style())
        self.statusbar.addPermanentWidget(self._tool_status_label)

        # Move tool hint — shown in status bar only when Move is active
        self._move_hint = QLabel(
            "Hint: Drag outside to move all selected ROIs | "
            "Drag a component to move independently | "
            "Ctrl+click to multi-select"
        )
        self._move_hint.setStyleSheet(_theme.hint_style())
        self._move_hint.setVisible(False)
        self.statusbar.addPermanentWidget(self._move_hint)

    # -- Canvas grid support -----------------------------------------------

    def _connect_canvas_signals(self):
        """Connect signals from the current active canvas."""
        self.canvas._selection.changed.connect(self._on_selection_count_changed)
        self.canvas.viewport_changed.connect(self._update_minimap_viewport)
        self.canvas.cursor_moved.connect(self._update_cursor_info)

    def _disconnect_canvas_signals(self, canvas):
        """Disconnect signals from a canvas before switching away."""
        try:
            canvas._selection.changed.disconnect(self._on_selection_count_changed)
        except RuntimeError:
            pass
        try:
            canvas.viewport_changed.disconnect(self._update_minimap_viewport)
        except RuntimeError:
            pass
        try:
            canvas.cursor_moved.disconnect(self._update_cursor_info)
        except RuntimeError:
            pass

    def _save_cell_state(self):
        """Persist live app-level state back into the active GridCell."""
        for c in self._canvas_grid.all_cells():
            if c.canvas is self.canvas:
                c.documents = self._documents
                c.active_doc_index = self._active_doc_index
                c.downsample_factor = self._downsample_factor
                c.adjustments = self._adjustments
                c.session_dir = self._session_dir
                c.roi_import_path = self._roi_import_path
                c.composite_mode = self._composite_mode
                c.active_channels = tuple(self.display_panel.get_active_channels())
                break

    def _on_active_cell_changed(self, cell):
        """Handle switching the active grid cell — swap all app-level refs."""
        old_canvas = self.canvas

        # Save current cell state (including its composite state, restored
        # when the cell becomes active again)
        self._save_cell_state()

        # Leave the old canvas showing what its cell shows (its composite
        # state is saved above and restored when the cell is active again);
        # only the app-level switch goes back to single view.
        if self._composite_mode:
            pending = getattr(self, '_full_composite_timer', None)
            if pending is not None and pending.isActive():
                self._refresh_composite()  # full merge replaces a slider preview
            self._composite_mode = False
            self.display_panel.composite_cb.blockSignals(True)
            self.display_panel.composite_cb.setChecked(False)
            self.display_panel.composite_cb.blockSignals(False)
            self._drop_inactive_display_caches()  # still the old cell's documents
        self._cancel_deferred_composite()

        # Clean up in-progress tool state on old canvas
        old_canvas.clear_polygon_preview()
        old_canvas.hide_brush_preview()
        old_canvas._hide_stamp_preview()

        # Disconnect old canvas signals
        self._disconnect_canvas_signals(old_canvas)

        # Swap app-level references
        self.canvas = cell.canvas
        self.layer_stack = cell.layer_stack
        self.undo_stack = cell.undo_stack
        self.undo_stack.on_change = self._on_edit_recorded
        self._adjustments = cell.adjustments
        self._documents = cell.documents
        self._active_doc_index = cell.active_doc_index
        self._downsample_factor = cell.downsample_factor
        self._session_dir = cell.session_dir
        self._roi_import_path = cell.roi_import_path

        # Reconnect canvas signals
        self._connect_canvas_signals()

        # Update panels
        self.layer_panel.set_layer_stack(cell.layer_stack)
        self.layer_panel.set_selection_model(cell.canvas._selection)

        # Create a fresh tool instance for the new canvas (avoids leaking
        # in-progress state like PolygonTool._vertices).  We bypass
        # canvas.set_tool() to avoid its side effects (offset flattening,
        # "All" selection clearing) which would mutate ROI state.
        tool_name = getattr(self.active_tool, 'name', None)
        if tool_name:
            from montaris.tools import get_tool_class
            # Clear old tool's scene items (e.g. transform handles)
            old_tool = self.active_tool
            if old_tool is not None and hasattr(old_tool, '_clear_handles'):
                old_tool._clear_handles(old_canvas)
            fresh_tool = get_tool_class(tool_name)(self)
            # Copy size/tolerance/stamp dims from the tool panel
            if hasattr(fresh_tool, 'size'):
                fresh_tool.size = self.tool_panel.size_slider.value()
            if hasattr(fresh_tool, 'tolerance'):
                fresh_tool.tolerance = self.tool_panel.tolerance_slider.value()
            if hasattr(fresh_tool, 'width'):
                fresh_tool.width = self.tool_panel.stamp_w_spin.value()
                fresh_tool.height = self.tool_panel.stamp_h_spin.value()
            self.active_tool = fresh_tool
            self.canvas._tool = fresh_tool
            self.canvas._update_cursor()
            # Keep ToolPanel in sync so slider/button handlers target the fresh tool
            self.tool_panel._current_tool = fresh_tool
            # Activate the tool on the new canvas (e.g. show transform handles)
            if hasattr(fresh_tool, 'on_activate'):
                fresh_tool.on_activate(self.canvas._active_layer, self.canvas)

        # Sync properties panel
        active_layer = self.canvas._active_layer
        self.properties_panel.set_layer(active_layer)

        # Sync adjustments
        self._set_live_adjustments(self._adjustments)

        # Update minimap and adjustments panel (clear if empty cell)
        if self.layer_stack.image_layer:
            self.minimap.set_image(self.layer_stack.image_layer.data)
            self.adjustments_panel.set_image_data(
                self._adjustment_source(self.layer_stack.image_layer))
        else:
            self.minimap.set_image(None)
            self.adjustments_panel.set_image_data(None)
        # Force minimap viewport/scene mapping to match the new canvas
        self._update_minimap_viewport()

        # Refresh document combo
        self._doc_combo.blockSignals(True)
        self._doc_combo.clear()
        for doc in self._documents:
            self._doc_combo.addItem(doc.name)
        if 0 <= self._active_doc_index < len(self._documents):
            self._doc_combo.setCurrentIndex(self._active_doc_index)
        self._doc_combo.blockSignals(False)

        # Sync display panel to the new cell's documents, restoring its
        # channel ticks and Composite View as they were when it was left
        checked = cell.active_channels
        if checked is None:
            checked = (self._active_doc_index,) if self._active_doc_index >= 0 else None
        self.display_panel.set_channels(
            [d.name for d in self._documents],
            set(checked) if checked is not None else None)
        if cell.composite_mode and self._documents:
            self._composite_mode = True
            self.display_panel.composite_cb.blockSignals(True)
            self.display_panel.composite_cb.setChecked(True)
            self.display_panel.composite_cb.blockSignals(False)
            self._refresh_composite()

        # Update status
        self.canvas.refresh_overlays()
        self._update_tint_btn()
        self._update_z_slider_visibility()
        tool_name = getattr(self.active_tool, 'name', 'None') if self.active_tool else 'None'
        roi_info = ""
        if active_layer and hasattr(active_layer, 'name'):
            roi_info = f"  |  {active_layer.name}"
        self._tool_status_label.setText(f"Tool: {tool_name}{roi_info}")

        r, c = cell.row, cell.col
        if not self._canvas_grid.is_single():
            self.toast.show(f"Active: cell ({r+1}, {c+1})", "info")

    def _show_grid_dialog(self):
        """Open the grid setup dialog."""
        dlg = GridSetupDialog(
            self._canvas_grid.rows, self._canvas_grid.cols, self)
        if dlg.exec() == QDialog.Accepted:
            rows, cols = dlg.result_size()
            if rows == self._canvas_grid.rows and cols == self._canvas_grid.cols:
                return
            # Save live state so has_content() checks are accurate
            self._save_cell_state()
            # Warn if shrinking would destroy cells with content
            dropped = self._canvas_grid.cells_to_be_dropped(rows, cols)
            has_work = [c for c in dropped if c.has_content()]
            if has_work:
                labels = ", ".join(
                    f"({c.row+1},{c.col+1})" for c in has_work)
                ans = QMessageBox.question(
                    self, "Discard cell data?",
                    f"Shrinking the grid will discard images/ROIs in "
                    f"cell(s) {labels}.\n\nContinue?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
                if ans != QMessageBox.Yes:
                    return
            # Disconnect old canvas signals before grid rebuild
            self._disconnect_canvas_signals(self.canvas)
            # Track whether setup_grid triggers _on_active_cell_changed
            old_canvas = self.canvas
            self._canvas_grid.setup_grid(rows, cols)
            cell = self._canvas_grid.active_cell
            if self.canvas is old_canvas:
                # _on_active_cell_changed did NOT fire (same cell stayed active)
                # — reconnect manually since we disconnected above
                self._connect_canvas_signals()
                self.canvas.refresh_overlays()
            # else: _on_active_cell_changed already handled everything
            self.toast.show(f"Grid: {rows} x {cols}", "info")

    def _setup_toolbar(self):
        """Add main toolbar with brush size and opacity controls (G.19, G.20)."""
        toolbar = QToolBar("Main Toolbar", self)
        toolbar.setObjectName("MainToolbar")
        toolbar.setMovable(True)
        toolbar.setStyleSheet(
            "QToolBar { background: transparent; border: none; spacing: 0px; }"
        )
        self.addToolBar(Qt.TopToolBarArea, toolbar)

        # Single container with items centred
        tb_widget = QWidget()
        tb_widget.setStyleSheet("background: transparent;")
        tb_lay = QHBoxLayout(tb_widget)
        tb_lay.setContentsMargins(4, 4, 4, 4)
        tb_lay.setSpacing(6)
        tb_lay.addStretch(1)

        # Toolbar button style
        _tb_btn_style = _theme.toolbar_btn_style()
        self._themed_tb_btns = []  # track for theme refresh
        self._toolbar_groups = []  # track group frames for theme refresh
        self._toolbar_seps = []   # track separators for theme refresh

        # -- Group 1: Undo / Redo --
        _undo_ico = _qta_icon('fa6s.rotate-left')
        undo_btn = AnimatedButton(_undo_ico, " Undo") if _undo_ico else AnimatedButton("\u21A9  Undo")
        undo_btn.setToolTip("Undo (Ctrl+Z)")
        undo_btn.setStyleSheet(_tb_btn_style)
        undo_btn.clicked.connect(self.undo)
        self._icon_registry.append((undo_btn, 'fa6s.rotate-left'))
        _redo_ico = _qta_icon('fa6s.rotate-right')
        redo_btn = AnimatedButton(_redo_ico, " Redo") if _redo_ico else AnimatedButton("Redo  \u21AA")
        redo_btn.setToolTip("Redo (Ctrl+Shift+Z)")
        redo_btn.setStyleSheet(_tb_btn_style)
        redo_btn.clicked.connect(self.redo)
        self._icon_registry.append((redo_btn, 'fa6s.rotate-right'))
        self._themed_tb_btns.extend([undo_btn, redo_btn])
        tb_lay.addWidget(undo_btn, 0, Qt.AlignVCenter)
        tb_lay.addWidget(self._toolbar_sep(), 0, Qt.AlignVCenter)
        tb_lay.addWidget(redo_btn, 0, Qt.AlignVCenter)
        tb_lay.addWidget(self._toolbar_sep(), 0, Qt.AlignVCenter)

        # -- Group 2: Brush size (nonlinear slider for fine control at low sizes) --
        self._tb_size_slider = QSlider(Qt.Horizontal)
        self._tb_size_slider.setRange(0, 1000)
        self._tb_size_slider.setFixedWidth(120)
        self._tb_size_slider.setStyleSheet(_theme.slider_style())
        self._tb_size_spin = QSpinBox()
        self._tb_size_spin.setRange(1, 2000)
        self._tb_size_spin.setValue(100)
        self._tb_size_spin.setStyleSheet(_theme.spinbox_style())
        tb_lay.addWidget(
            self._toolbar_group(QLabel("Brush Size"), self._tb_size_slider, self._tb_size_spin),
            0, Qt.AlignVCenter,
        )
        tb_lay.addWidget(self._toolbar_sep(), 0, Qt.AlignVCenter)

        # Nonlinear mapping: slider position (0–1000) ↔ brush size (1–2000)
        # size = 1 + (pos/1000)² × 1999  →  ~22% of slider range covers 1–100
        import math

        def _pos_to_size(pos):
            return max(1, min(2000, 1 + round((pos / 1000.0) ** 2 * 1999)))

        def _size_to_pos(size):
            return max(0, min(1000, round(math.sqrt((size - 1) / 1999.0) * 1000)))

        self._brush_syncing = False

        def _slider_to_size(pos):
            if self._brush_syncing:
                return
            self._brush_syncing = True
            s = _pos_to_size(pos)
            self._tb_size_spin.setValue(s)
            self.tool_panel.size_slider.setValue(s)
            self._brush_syncing = False

        def _size_to_slider(size):
            if self._brush_syncing:
                return
            self._brush_syncing = True
            self._tb_size_slider.setValue(_size_to_pos(size))
            self._tb_size_spin.setValue(size)
            self._brush_syncing = False

        def _spin_to_all(size):
            if self._brush_syncing:
                return
            self._brush_syncing = True
            self._tb_size_slider.setValue(_size_to_pos(size))
            self.tool_panel.size_slider.setValue(size)
            self._brush_syncing = False

        self._tb_size_slider.valueChanged.connect(_slider_to_size)
        self.tool_panel.size_slider.valueChanged.connect(_size_to_slider)
        self._tb_size_spin.valueChanged.connect(_spin_to_all)
        # Set initial slider position
        self._tb_size_slider.setValue(_size_to_pos(100))

        # -- Group 3: Global opacity --
        self._global_opacity_slider = QSlider(Qt.Horizontal)
        self._global_opacity_slider.setRange(0, 100)
        self._global_opacity_slider.setValue(100)
        self._global_opacity_slider.setFixedWidth(120)
        self._global_opacity_slider.setStyleSheet(_theme.slider_style())
        self._global_opacity_spin = QSpinBox()
        self._global_opacity_spin.setRange(0, 100)
        self._global_opacity_spin.setValue(100)
        self._global_opacity_spin.setSuffix("%")
        self._global_opacity_spin.setStyleSheet(_theme.spinbox_style())
        tb_lay.addWidget(
            self._toolbar_group(QLabel("Global Opacity"), self._global_opacity_slider, self._global_opacity_spin),
            0, Qt.AlignVCenter,
        )
        tb_lay.addWidget(self._toolbar_sep(), 0, Qt.AlignVCenter)

        self._global_opacity_slider.valueChanged.connect(self._global_opacity_spin.setValue)
        self._global_opacity_spin.valueChanged.connect(self._global_opacity_slider.setValue)
        self._global_opacity_slider.valueChanged.connect(self._on_global_opacity_changed)

        # -- Group 4: Document switcher --
        self._doc_combo = QComboBox()
        self._doc_combo.setFixedWidth(150)
        self._doc_combo.setStyleSheet(_theme.combobox_style())
        self._doc_combo.currentIndexChanged.connect(self._switch_to_document)

        self._tint_btn = AnimatedButton("Tint")
        self._tint_btn.setFixedWidth(50)
        self._tint_btn.setStyleSheet(_tb_btn_style)
        self._tint_btn.setToolTip("Set display tint color for current channel (right-click to clear)")
        self._tint_btn.clicked.connect(self._pick_tint_color)
        self._tint_btn.setContextMenuPolicy(Qt.CustomContextMenu)
        self._tint_btn.customContextMenuRequested.connect(self._clear_tint_color)
        self._themed_tb_btns.append(self._tint_btn)
        tb_lay.addWidget(
            self._toolbar_group(QLabel("Montage"), self._doc_combo, self._tint_btn),
            0, Qt.AlignVCenter,
        )
        tb_lay.addWidget(self._toolbar_sep(), 0, Qt.AlignVCenter)

        # -- Group 5: Save Progress --
        _save_ico = _qta_icon('fa6s.floppy-disk')
        self._save_progress_btn = AnimatedButton(_save_ico, " Save Progress") if _save_ico else AnimatedButton("\u2B07  Save Progress")
        self._save_progress_btn.setToolTip("Ctrl+Shift+S")
        self._save_progress_btn.setStyleSheet(_tb_btn_style)
        self._save_progress_btn.clicked.connect(self.save_session_progress)
        self._icon_registry.append((self._save_progress_btn, 'fa6s.floppy-disk'))
        self._themed_tb_btns.append(self._save_progress_btn)
        self._save_progress_btn.setVisible(False)
        self._save_progress_shortcut = QAction(self)
        self._save_progress_shortcut.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self._save_progress_shortcut.triggered.connect(self.save_session_progress)
        self._save_progress_shortcut.setEnabled(False)
        self.addAction(self._save_progress_shortcut)
        tb_lay.addWidget(self._save_progress_btn, 0, Qt.AlignVCenter)
        # Screenshot shortcut (button is in menu bar corner)
        _screenshot_shortcut = QAction(self)
        _screenshot_shortcut.setShortcut(QKeySequence("Ctrl+Shift+P"))
        _screenshot_shortcut.triggered.connect(self._take_app_screenshot)
        self.addAction(_screenshot_shortcut)

        # -- Group 6: View in 3D (z-stacks only) --
        tb_lay.addWidget(self._toolbar_sep(), 0, Qt.AlignVCenter)
        _view3d_ico = _qta_icon('fa6s.cube')
        self._view3d_btn = AnimatedButton(_view3d_ico, " View in 3D") if _view3d_ico else AnimatedButton("\u2B22  View in 3D")
        self._view3d_btn.setToolTip("Open a 3D volume view of any loaded z-stacks")
        self._view3d_btn.setStyleSheet(_tb_btn_style)
        self._view3d_btn.clicked.connect(self._open_view_3d)
        self._icon_registry.append((self._view3d_btn, 'fa6s.cube'))
        self._themed_tb_btns.append(self._view3d_btn)
        tb_lay.addWidget(self._view3d_btn, 0, Qt.AlignVCenter)

        tb_lay.addStretch(1)

        toolbar.addWidget(tb_widget)

    def _toolbar_group(self, *widgets):
        """Wrap widgets in a styled QFrame for visual grouping."""
        frame = QFrame()
        frame.setStyleSheet(_theme.toolbar_group_style())
        lay = QHBoxLayout(frame)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)
        for w in widgets:
            lay.addWidget(w)
        self._toolbar_groups.append(frame)
        return frame

    def _toolbar_sep(self):
        """Create a vertical pipe separator for the toolbar."""
        sep = QFrame()
        sep.setFrameShape(QFrame.VLine)
        sep.setFixedWidth(2)
        sep.setFixedHeight(24)
        sep.setStyleSheet(
            f"color: {'#555' if _theme.is_dark() else '#bbb'};"
        )
        self._toolbar_seps.append(sep)
        return sep

    def _update_cursor_info(self, x, y, value):
        roi_info = ""
        if self.canvas._active_layer and getattr(self.canvas._active_layer, 'is_roi', False):
            mask = self.canvas._active_layer.mask
            if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]:
                roi_info = f"  ROI: {'yes' if mask[y, x] > 0 else 'no'}"
        self.statusbar.showMessage(f"X: {x}  Y: {y}  Value: {value}{roi_info}")

    def _toggle_left_sidebar(self):
        self._left_collapsed = not getattr(self, '_left_collapsed', False)
        left_docks = [self._tool_dock, self._minimap_dock, self._perf_dock]
        if self._left_collapsed:
            # Remember which docks were visible before collapsing
            self._left_dock_vis = {d: d.isVisible() for d in left_docks}
            for d in left_docks:
                d.setVisible(False)
            self._left_toolbar.setVisible(True)
        else:
            self._left_toolbar.setVisible(False)
            saved = getattr(self, '_left_dock_vis', {})
            for d in left_docks:
                d.setVisible(saved.get(d, True))

    def _toggle_right_sidebar(self):
        self._right_collapsed = not getattr(self, '_right_collapsed', False)
        right_docks = [self._layer_dock, self._details_dock]
        if self._right_collapsed:
            for d in right_docks:
                d.setVisible(False)
            self._right_toolbar.setVisible(True)
        else:
            self._right_toolbar.setVisible(False)
            for d in right_docks:
                d.setVisible(True)

    def _toggle_active_visibility(self):
        """Toggle visibility of the active ROI layer."""
        layer = self.canvas._active_layer
        if layer:
            layer.visible = not layer.visible
            self.layer_panel.refresh()
            if getattr(layer, 'is_roi', False):
                # Hide/show it on the canvas and in 3D, as the tick box does
                self._on_roi_visibility_toggled(layer)
            else:
                self.canvas.update()

    def _expand_right_to_layers(self):
        """Expand right sidebar showing the layer panel."""
        if self._right_collapsed:
            self._toggle_right_sidebar()

    def _expand_right_to_details(self):
        """Expand right sidebar showing the details panel."""
        if self._right_collapsed:
            self._toggle_right_sidebar()
        self._details_dock.setVisible(True)

    def _on_global_opacity_changed(self, value):
        """Update global opacity factor from toolbar slider."""
        self.layer_stack._global_opacity_factor = value / 100.0
        self.canvas.refresh_overlays_lut_only()

    def _toggle_accel(self, checked):
        """Toggle Numba JIT acceleration."""
        try:
            from montaris.core.accel import set_enabled, get_mode, HAS_NUMBA
            if checked and not HAS_NUMBA:
                self._accel_act.setChecked(False)
                QMessageBox.warning(self, "Numba Not Available",
                    "JIT acceleration requires the numba package.\n"
                    "Install with: pip install numba")
                return
            set_enabled(checked)
            mode = get_mode()
            self.settings.setValue("use_jit_accel", checked)
            if checked:
                self.toast.show(f"JIT acceleration enabled — {mode}", "success")
            else:
                self.toast.show("JIT acceleration disabled (numpy fallback)", "success")
        except ImportError:
            self._accel_act.setChecked(False)
            self.toast.show("Acceleration module not available", "error")
        # Re-render with new backend
        if self.layer_stack.image_layer is not None:
            self.canvas.refresh_overlays()

    def _on_tool_changed(self, tool):
        self.active_tool = tool
        self.canvas.set_tool(tool)
        # Update tool status (G.14)
        tool_name = getattr(tool, 'name', 'None') if tool else 'None'
        roi_info = ""
        if self.canvas._active_layer and hasattr(self.canvas._active_layer, 'name'):
            roi_info = f"  |  {self.canvas._active_layer.name}"
        self._tool_status_label.setText(f"Tool: {tool_name}{roi_info}")
        self._move_hint.setVisible(tool_name in ('Move (selected)', 'Move All'))
        # Sync collapsed toolbar actions
        for name, act in self._left_tool_actions.items():
            act.setChecked(name == tool_name)

    def _on_layers_changed(self):
        """Refresh 2D and 3D overlays after any LayerPanel mutation.

        Replaces the bare ``canvas.refresh_overlays`` connection so 3D ROI
        changes (duplicate, merge, reorder, visibility, opacity) also
        redraw the vispy labels overlay in lockstep with the sidebar.
        Routes through the meta-only fast path: visibility/opacity/colour
        edits become sub-ms cmap reassignments instead of multi-second
        full rebuilds. Add/delete falls back to the full rebuild via the
        keyset check inside ``refresh_labels_meta_only``.
        """
        self.canvas.refresh_overlays()
        if self._view3d_panel is not None:
            self._view3d_panel.refresh_labels_meta_only()

    def _on_roi_visibility_toggled(self, roi):
        """One ROI shown/hidden (its tick box, or the toolbar eye button):
        redraw only that ROI (a full refresh re-rendered every ROI, up to
        ~1 s on big sections) and refresh the 3D overlay."""
        self.canvas.refresh_roi_visibility(roi)
        if self._view3d_panel is not None:
            self._view3d_panel.refresh_labels_meta_only()

    def _on_layer_selected(self, layer):
        self.canvas.set_active_layer(layer)
        self.properties_panel.set_layer(layer)
        # Update tool status (G.14)
        tool_name = getattr(self.active_tool, 'name', 'None') if self.active_tool else 'None'
        roi_info = f"  |  {layer.name}" if layer and hasattr(layer, 'name') else ""
        self._tool_status_label.setText(f"Tool: {tool_name}{roi_info}")
        # Push the selected 3D ROI id (if any) into the 3D viewer so the
        # next paint stroke extends it instead of allocating a new id.
        if self._view3d_panel is not None:
            is_volume = getattr(layer, 'is_volume', False)
            lid = getattr(layer, 'label_id', None) if is_volume else None
            self._view3d_panel.set_active_volume_roi_id(
                lid, doc=getattr(layer, '_doc', None) if is_volume else None)

    _NON_DRAWING_TOOLS = {'Hand', 'Select ROI', 'Transform (selected)', 'Transform All',
                          'Move (selected)', 'Move All'}

    def _on_roi_added(self):
        # While the 3D viewer is open, "Add ROI" reserves a new 3D label so
        # the next paint stroke extends it — a fresh 2D ROILayer here would
        # be useless in 3D (label id None, can't be painted into labels_3d).
        if self._view3d_panel is not None:
            self._add_volume_roi()
            return
        if self.layer_stack.image_layer is None:
            QMessageBox.information(self, "Info", "Load an image first.")
            return
        h, w = self.layer_stack.image_layer.shape[:2]
        base = f"ROI {len(self.layer_stack.roi_layers) + 1}"
        name = generate_unique_roi_name(base, self.layer_stack.roi_layers)
        roi = ROILayer(name, w, h)
        self.layer_stack.add_roi(roi)
        from montaris.core.undo import AddROIUndoCommand
        self.undo_stack.push(AddROIUndoCommand(self.layer_stack, roi))
        self.canvas.refresh_overlays()
        self.layer_panel.refresh()

        # Auto-select the new ROI (its row, wherever an A-Z sort put it)
        row = self.layer_panel.row_for_roi_index(len(self.layer_stack.roi_layers) - 1)
        self.layer_panel.list_widget.setCurrentRow(row)
        # Switch to Brush only if current tool isn't a drawing tool
        current = getattr(self.canvas._tool, 'name', None)
        if current is None or current in self._NON_DRAWING_TOOLS:
            self.tool_panel._select_tool('Brush')

    @staticmethod
    def _coerce_labels_source(data):
        """Return ``(labels, coerced)`` using napari-style integer coercion."""
        data = np.asarray(data)
        if np.issubdtype(data.dtype, np.integer):
            return data, False
        labels = np.nan_to_num(
            data, nan=0.0, posinf=0.0, neginf=0.0,
        ).astype(np.int64)
        return labels, True

    @staticmethod
    def _labels_dtype_for_max_id(max_id):
        """Return the narrowest unsigned dtype that can hold ``max_id``."""
        max_id = int(max_id)
        if max_id <= np.iinfo(np.uint8).max:
            return np.uint8
        if max_id <= np.iinfo(np.uint16).max:
            return np.uint16
        if max_id <= np.iinfo(np.uint32).max:
            return np.uint32
        raise ValueError(
            f"label id {max_id} exceeds uint32 range "
            f"({np.iinfo(np.uint32).max})"
        )

    def _convert_volume_image_to_label_layers(self, doc):
        """Convert a volume doc into 3D ROI labels visible in the 3D viewer."""
        volume = getattr(doc, 'volume_data', None)
        if volume is None:
            return False
        data = np.asarray(volume)
        if data.ndim != 3:
            QMessageBox.information(
                self,
                "Unsupported image",
                "Convert to Labels in 3D currently supports single-channel 3D images only.",
            )
            return True

        labels, coerced = self._coerce_labels_source(data)
        # Empty-source check is folded into the ``values.size == 0``
        # path below — that path's ``had_any_source`` re-runs the
        # scan only when ``assign_mask`` was empty, which is rare.
        # Skipping the eager scan here saves ~150 ms on every
        # convert call against the GQR neuron file.
        from montaris.core.undo import (
            AddVolumeROIUndoCommand,
            VolumeFillUndoCommand,
        )
        from montaris.core.multi_undo import CompoundUndoCommand
        from montaris.layers import VolumeROILayer

        labels_3d = doc.ensure_labels_3d()
        # Shape-mismatch guard: ``ensure_labels_3d`` allocates against
        # the doc's active 2D image_layer, but for volumes the user
        # may have switched the doc's volume_data to a different
        # z-stack while a stale labels_3d lingers (synced-mode swap,
        # external mutation, undo replay). The wand path defends this
        # invariant at view_3d.py; the conversion must too — without
        # it, ``(labels != 0) & (labels_3d == 0)`` either broadcast-
        # errors or silently produces wrong-shape masks that scramble
        # downstream indexing.
        if labels_3d.shape != labels.shape:
            QMessageBox.warning(
                self,
                "Shape mismatch",
                f"The displayed volume {labels.shape} does not match the "
                f"document's existing labels volume {labels_3d.shape}. "
                f"Close and reopen the document, or clear the existing "
                f"3D ROIs, then retry.",
            )
            return True
        # ``assign_mask`` is the only full-volume scan we need (one
        # combined ``(labels != 0) & (labels_3d == 0)`` pass, ~300 ms
        # on the GQR file). The previous separate ``np.any(labels_3d != 0)``
        # for ``had_existing`` was a redundant ~150 ms scan.
        assign_mask = (labels != 0) & (labels_3d == 0)
        value_blocks = [
            np.unique(labels[z][assign_mask[z]])
            for z in range(labels.shape[0])
            if assign_mask[z].any()
        ]
        values = (
            np.unique(np.concatenate(value_blocks))
            if value_blocks else
            np.empty((0,), dtype=labels.dtype)
        )

        if values.size == 0:
            # Distinguish "no labels at all in source" from "existing 3D
            # ROIs already cover everything". Cheap because we already
            # know ``assign_mask`` is empty — checking the source for
            # any non-zero is one more scan but only on this rare path.
            had_any_source = bool(np.any(labels != 0))
            msg = (
                "Existing 3D ROIs already occupy every non-zero voxel in the "
                "displayed volume."
                if had_any_source else
                "The displayed volume contains no non-zero integer labels to convert."
            )
            QMessageBox.information(self, "No labels found", msg)
            return True

        if values.size > 512:
            reply = QMessageBox.warning(
                self,
                "Large conversion",
                f"This will create {int(values.size)} 3D ROI layers.\n\nContinue?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return True

        existing = list(self.layer_stack.roi_layers)
        added = []
        commands = []

        with busy_cursor(
            "Converting volume to labels...", self, log_as="labels.convert_volume"
        ):
            max_new_id = int(doc.labels_next_id + values.size - 1)
            try:
                target_dtype = self._labels_dtype_for_max_id(max_new_id)
            except ValueError as e:
                QMessageBox.warning(self, "Unsupported labels", str(e))
                return True
            if max_new_id > np.iinfo(labels_3d.dtype).max:
                doc.promote_labels_dtype(target_dtype)
                labels_3d = doc.labels_3d

            # Pump events every ~32 reservations so the OS doesn't mark
            # the app as Not Responding during the 6+ s conversion. The
            # user reported a "force quit / keep waiting" dialog while
            # converting the GQR neuron file. ``ExcludeUserInputEvents``
            # is critical: ``busy_cursor`` only sets the cursor — it
            # does NOT block clicks, so a plain ``processEvents()``
            # would let a user click Delete/Clear All mid-loop and
            # mutate ``roi_layers`` while we're still appending. The
            # exclude flag drains paints + timers but blocks user
            # input events.
            for i, value in enumerate(values.tolist()):
                name = generate_unique_roi_name(
                    f"Label {int(value)}", existing + added,
                )
                color = self.layer_stack.next_color()
                lid = doc.reserve_label_id(
                    name=name,
                    color=color,
                    opacity=128,
                    visible=True,
                    fill_mode="solid",
                )
                wrapper = VolumeROILayer(doc, lid)
                added.append(wrapper)
                if (i & 0x1F) == 0:  # every 32 iterations
                    QApplication.processEvents(QEventLoop.ExcludeUserInputEvents)

            new_ids = np.asarray(
                [wrapper.label_id for wrapper in added], dtype=labels_3d.dtype,
            )
            group_count = len(added)
            min_z = np.full(group_count, labels.shape[0], dtype=np.int32)
            max_z = np.full(group_count, -1, dtype=np.int32)
            min_y = np.full(group_count, labels.shape[1], dtype=np.int32)
            max_y = np.full(group_count, -1, dtype=np.int32)
            min_x = np.full(group_count, labels.shape[2], dtype=np.int32)
            max_x = np.full(group_count, -1, dtype=np.int32)

            for z in range(labels.shape[0]):
                plane_mask = assign_mask[z]
                if not plane_mask.any():
                    continue
                ys, xs = np.nonzero(plane_mask)
                plane_vals = labels[z][plane_mask]
                plane_idx = np.searchsorted(values, plane_vals)
                touched = np.unique(plane_idx)
                min_z[touched] = np.minimum(min_z[touched], z)
                max_z[touched] = np.maximum(max_z[touched], z)
                np.minimum.at(min_y, plane_idx, ys)
                np.maximum.at(max_y, plane_idx, ys)
                np.minimum.at(min_x, plane_idx, xs)
                np.maximum.at(max_x, plane_idx, xs)
                labels_3d[z][plane_mask] = new_ids[plane_idx]
                if (z & 0x0F) == 0:  # every 16 z-planes
                    QApplication.processEvents(QEventLoop.ExcludeUserInputEvents)

            for idx, wrapper in enumerate(added):
                if max_z[idx] < 0:
                    continue
                bbox = (
                    int(min_z[idx]), int(max_z[idx]) + 1,
                    int(min_y[idx]), int(max_y[idx]) + 1,
                    int(min_x[idx]), int(max_x[idx]) + 1,
                )
                z0, z1, y0, y1, x0, x1 = bbox
                mask_crop = (
                    assign_mask[z0:z1, y0:y1, x0:x1]
                    & (labels[z0:z1, y0:y1, x0:x1] == values[idx])
                )
                self.layer_stack.roi_layers.append(wrapper)
                add_cmd = AddVolumeROIUndoCommand(
                    self.layer_stack, doc, wrapper.label_id, wrapper,
                )
                fill_cmd = VolumeFillUndoCommand(
                    doc, bbox, mask_crop, 0, wrapper.label_id,
                )
                commands.append(CompoundUndoCommand([add_cmd, fill_cmd]))
                if (idx & 0x1F) == 0:  # every 32 ROIs
                    QApplication.processEvents(QEventLoop.ExcludeUserInputEvents)

        self.undo_stack.push(CompoundUndoCommand(commands))
        self.layer_stack.changed.emit()
        self.layer_panel.refresh()
        self.canvas.refresh_overlays()
        if self._view3d_panel is not None:
            self._view3d_panel.refresh_labels()
        self._select_roi_layer(added[0])

        msg = f"Converted image to {len(added)} 3D ROI layer(s)"
        if coerced:
            msg += " (non-integer values truncated)"
        self.toast.show(msg, "success")
        return True

    def convert_image_to_label_layers(self):
        """Convert the displayed image row into one ROI per non-zero label.

        Mirrors napari's conversion rule by coercing non-integer image data
        to integers first. Because Montaris doesn't have a standalone 2D
        labels layer, each unique non-zero value becomes its own ``ROILayer``.
        """
        if self._view3d_panel is not None:
            doc = getattr(self._view3d_panel, '_primary_doc', None)
            if doc is not None and getattr(doc, 'volume_data', None) is not None:
                if self._convert_volume_image_to_label_layers(doc):
                    return

        image_layer = self.layer_stack.image_layer
        if image_layer is None:
            QMessageBox.information(self, "No image", "Load an image first.")
            return

        data = np.asarray(image_layer.data)
        if data.ndim != 2:
            QMessageBox.information(
                self,
                "Unsupported image",
                "Convert to Labels currently supports single-channel 2D images only.",
            )
            return

        labels, coerced = self._coerce_labels_source(data)

        values = np.unique(labels)
        values = values[values != 0]
        if values.size == 0:
            QMessageBox.information(
                self,
                "No labels found",
                "The displayed image contains no non-zero integer labels to convert.",
            )
            return

        if values.size > 512:
            reply = QMessageBox.warning(
                self,
                "Large conversion",
                f"This will create {int(values.size)} ROI layers.\n\nContinue?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

        from montaris.core.rle import rle_encode
        from montaris.core.undo import AddROIUndoCommand
        from montaris.core.multi_undo import CompoundUndoCommand

        added = []
        existing = list(self.layer_stack.roi_layers)
        with busy_cursor(
            "Converting image to labels...", self, log_as="labels.convert_image"
        ):
            for i, value in enumerate(values.tolist()):
                mask = (labels == value)
                if not mask.any():
                    continue
                rle_bytes, rle_shape = rle_encode(
                    mask.astype(np.uint8, copy=False) * 255
                )
                roi = ROILayer.__new__(ROILayer)
                roi.name = generate_unique_roi_name(
                    f"Label {int(value)}", existing + added,
                )
                roi._mask = None
                roi._rle_data = rle_bytes
                roi._mask_shape = rle_shape
                roi.color = self.layer_stack.next_color()
                roi.opacity = 128
                roi.visible = True
                roi.fill_mode = "solid"
                roi._dirty_rect = None
                roi.offset_x = 0
                roi.offset_y = 0
                roi._cached_bbox = None
                roi._bbox_valid = False
                self.layer_stack.roi_layers.append(roi)
                added.append(roi)
                # Pump events so the OS doesn't mark the app as Not
                # Responding during long conversions (user reported
                # a "force quit / keep waiting" dialog). Exclude
                # user input events — busy_cursor only sets the
                # cursor, it does NOT block clicks; without the
                # exclude flag a Delete or Clear All click during
                # the loop would mutate ``roi_layers`` mid-append.
                if (i & 0x1F) == 0:
                    QApplication.processEvents(QEventLoop.ExcludeUserInputEvents)

        if not added:
            QMessageBox.information(
                self,
                "No labels found",
                "The displayed image contains no non-zero integer labels to convert.",
            )
            return

        self.undo_stack.push(
            CompoundUndoCommand(
                [AddROIUndoCommand(self.layer_stack, roi) for roi in added]
            )
        )
        self.layer_stack.changed.emit()
        self.layer_panel.refresh()
        self.canvas.refresh_overlays()
        self._select_roi_layer(added[0])

        current = getattr(self.canvas._tool, 'name', None)
        if current is None or current in self._NON_DRAWING_TOOLS:
            self.tool_panel._select_tool('Brush')

        msg = f"Converted image to {len(added)} ROI layer(s)"
        if coerced:
            msg += " (non-integer values truncated)"
        self.toast.show(msg, "success")

    def _add_volume_roi(self):
        """Create an empty 3D ROI and register it with the 3D viewer.

        Invoked by the Add ROI button while the 3D panel is open. Reserves
        a label id in the primary volume doc, wraps it as a VolumeROILayer,
        and auto-selects it so the user's next paint stroke fills into that
        label instead of allocating a new one.
        """
        doc = next(
            (d for d in self._documents if getattr(d, 'volume_data', None) is not None),
            None,
        )
        if doc is None:
            QMessageBox.information(self, "Info", "Load a z-stack first.")
            return
        try:
            doc.ensure_labels_3d()
        except Exception:
            return
        lid = doc.reserve_label_id()
        doc.labels_meta[lid]["name"] = generate_unique_roi_name(
            f"3D ROI {lid}", self.layer_stack.roi_layers,
        )
        # _on_3d_label_added handles color assignment, wrapper creation,
        # LayerPanel refresh, and auto-select.
        self._on_3d_label_added(doc, lid)

    def _on_roi_removed(self, index):
        removed = self.layer_stack.get_roi(index)
        if removed is not None:
            entries = [(index, removed)]
        else:
            entries = []
        # For 3D ROIs, also drop the voxels from labels_3d and the meta entry.
        # Without this the 3D overlay keeps showing the deleted ROI because
        # its label id is still live in the labels volume. Note: undo will
        # restore the wrapper but not the voxels — an accepted tradeoff vs.
        # snapshotting the full 3D mask in the undo record.
        if removed is not None and getattr(removed, 'is_volume', False):
            doc = getattr(removed, '_doc', None)
            lid = getattr(removed, 'label_id', None)
            if doc is not None and lid is not None:
                doc.release_label_id(int(lid))
        self.layer_stack.remove_roi(index)
        # Push undo command so deleted ROI can be recovered
        if entries:
            from montaris.core.undo import RemoveROIUndoCommand
            self.undo_stack.push(RemoveROIUndoCommand(self.layer_stack, entries))
        # Clean stale reference from selection
        if removed and self.canvas._selection.contains(removed):
            self.canvas._selection.remove(removed)
        self.canvas.set_active_layer(None)
        self.canvas.refresh_overlays()
        self.layer_panel.refresh()
        self.properties_panel.set_layer(None)
        # Rebuild the 3D labels overlay so the deleted ROI's voxels disappear
        # from the vispy view. Cheap when no 3D panel is open.
        if self._view3d_panel is not None:
            self._view3d_panel.refresh_labels()

    def _on_all_cleared(self):
        tool = self.canvas._tool
        if tool is not None and hasattr(tool, '_clear_handles'):
            tool._clear_handles(self.canvas)
        self.canvas._active_layer = None
        self.canvas._selection._layers.clear()
        self.canvas.refresh_overlays()
        self.layer_panel.refresh()
        self.properties_panel.set_layer(None)
        if self._view3d_panel is not None:
            self._view3d_panel.refresh_labels()

    # -- Display mode callbacks (Phase 2) --

    def _on_display_mode_changed(self, mode):
        self._compositor.mode = mode
        if self._composite_mode:
            self._refresh_composite()
        else:
            self.canvas.refresh_image()

    def _on_channels_changed(self, active_indices):
        """Route channel-checkbox changes into the canvas.

        Composite on: just recompose using the new active set.
        Composite off: checking >1 auto-enables composite (the only way to
        see multiple channels at once); checking exactly 1 makes that doc
        active, which is the non-composite single-channel view.
        """
        if self._composite_mode:
            self._refresh_composite()
            return
        if len(active_indices) >= 2:
            self.display_panel.composite_cb.setChecked(True)
            return
        if len(active_indices) == 1:
            idx = active_indices[0]
            if 0 <= idx < len(self._documents) and idx != self._active_doc_index:
                self._doc_combo.setCurrentIndex(idx)

    def _set_live_adjustments(self, adj):
        """Make ``adj`` what the sliders, the canvas and the active grid cell use."""
        self._adjustments = adj
        self.canvas._adjustments = adj
        if hasattr(self.adjustments_panel, '_adjustments'):
            self.adjustments_panel._adjustments = adj
            self.adjustments_panel._sync_sliders()
        if hasattr(self, '_canvas_grid') and self._canvas_grid.active_cell:
            self._canvas_grid.active_cell.adjustments = adj

    def _on_composite_toggled(self, checked):
        self._cancel_deferred_composite()
        self._composite_mode = checked
        if checked:
            self._refresh_composite()
        else:
            # Restore single-channel view
            self.canvas.set_tint_color(self._get_active_tint())
            self.canvas.refresh_image()
            img = self.layer_stack.image_layer
            self.minimap.set_image(img.data if img is not None else None)
            self._drop_inactive_display_caches()

    def _drop_inactive_display_caches(self):
        """Free the uint8 display copies of every document but the active one.

        The composite keeps one per channel; the single view needs only the
        active channel's.
        """
        for i, doc in enumerate(self._documents):
            if i != self._active_doc_index and doc.image_layer is not None:
                doc.image_layer._display_u8_cache = None

    def _cancel_deferred_composite(self):
        """Stop a pending full composite redraw (slider preview follow-up)."""
        timer = getattr(self, '_full_composite_timer', None)
        if timer is not None:
            timer.stop()

    def _refresh_composite(self, region=None, step=1):
        """Compose all active channel documents into a single RGB image.

        Each channel is scaled to uint8 exactly as the single-channel view
        scales it, given its own brightness/contrast (the active channel's
        live settings, the others' saved ones, as in ImageJ's composite
        mode), then coloured by its tint. A channel with no tint gets the
        default colour for its document position (red, green, blue, cyan,
        ...), so its colour stays the same when other channels are switched
        off.

        ``region=(x0, y0, x1, y1)`` composes only that part of the image,
        sampled every ``step`` pixels, and draws it as a preview over the
        full image: the quick redraw while an adjustment slider moves.
        """
        from montaris.core.display_modes import FALSE_COLOR_LUTS, layer_display_uint8
        if region is None:
            self._cancel_deferred_composite()
        if not self._documents:
            return
        ch_arrays = []
        for i in self.display_panel.get_active_channels():
            if not 0 <= i < len(self._documents):
                continue
            doc = self._documents[i]
            if doc.image_layer is None:
                continue
            tint = doc.tint_color
            if tint is not None:
                rgb = (tint[0] / 255.0, tint[1] / 255.0, tint[2] / 255.0)
            else:
                rgb = FALSE_COLOR_LUTS[i % len(FALSE_COLOR_LUTS)]
            u8 = layer_display_uint8(doc.image_layer)
            if i == self._active_doc_index:
                adj = self._adjustments
            else:
                adj = ImageAdjustments(**doc.adjustments)
                if (adj.contrast != 0.0 and adj._window_min < 0
                        and '_pivot' not in doc.adjustments):
                    # Contrast pivots on the mean of the plane shown (as
                    # set_image_data() does for the active channel). The Z
                    # slider drops the saved pivot when the plane changes;
                    # measure it once and keep it.
                    adj.set_pivot(u8)
                    doc.adjustments['_pivot'] = adj._pivot
            if region is not None:
                x0, y0, x1, y1 = region
                u8 = u8[y0:y1:step, x0:x1:step]
            if adj is not None and not adj.is_identity():
                u8 = adj.apply(u8)  # 256-entry table on uint8
            # LUT index = position in ch_arrays, which is what compose() reads.
            self._compositor.set_lut(len(ch_arrays), rgb)
            ch_arrays.append(u8)
        if ch_arrays:
            composite = self._compositor.compose(ch_arrays)
        elif region is not None:
            return
        else:
            # No channel ticked: black, at the image's size, so a stale merge
            # or slider preview doesn't stay on screen.
            layer = self.layer_stack.image_layer
            if layer is None:
                return
            composite = np.zeros(layer.data.shape[:2] + (3,), dtype=np.uint8)
        self.canvas.set_tint_color(None)
        if region is not None:
            self.canvas.show_image_preview(composite, *region)
            return
        self.canvas.refresh_image_from_array(composite, apply_adjustments=False)
        # The minimap shows what the canvas shows; a strided copy keeps it
        # small (it is thumbnailed to the widget size anyway).
        mini_step = max(1, max(composite.shape[:2]) // 1024)
        self.minimap.set_image(np.ascontiguousarray(composite[::mini_step, ::mini_step]))
        self._update_minimap_viewport()

    def _on_adjustments_changed(self, adjustments):
        self._adjustments = adjustments
        self.canvas._adjustments = adjustments
        # Persist into the active grid cell so switching away/back preserves them
        if hasattr(self, '_canvas_grid') and self._canvas_grid.active_cell:
            self._canvas_grid.active_cell.adjustments = adjustments
        # Debounce: coalesce rapid slider ticks into a single update
        if not hasattr(self, '_adj_timer'):
            self._adj_timer = QTimer(self)
            self._adj_timer.setSingleShot(True)
            self._adj_timer.setInterval(16)  # ~60fps cap
            self._adj_timer.timeout.connect(self._apply_adjustments)
        self._adj_timer.start()

    def _apply_adjustments(self):
        if not self._composite_mode:
            self.canvas.refresh_adjustments()
            return
        # Small image (up to LARGE_IMAGE_PIXELS, the single view's
        # threshold too): merge it whole on every tick.
        img = self.layer_stack.image_layer
        if img is None or img.data.shape[0] * img.data.shape[1] <= LARGE_IMAGE_PIXELS:
            self._refresh_composite()
            return
        # Large image: while the slider moves, merge only the part in view,
        # sampled at about screen resolution (as the single view previews
        # only the viewport), then the whole image once the slider rests.
        region = self.canvas.visible_image_region()
        if region is not None:
            step = max(1, int(1.0 / self.canvas.view_scale()))
            self._refresh_composite(region=region, step=step)
        if not hasattr(self, '_full_composite_timer'):
            self._full_composite_timer = QTimer(self)
            self._full_composite_timer.setSingleShot(True)
            self._full_composite_timer.setInterval(300)
            self._full_composite_timer.timeout.connect(self._deferred_full_composite)
        self._full_composite_timer.start()

    def _deferred_full_composite(self):
        """Slider at rest: merge the whole image, unless composite was switched off."""
        if self._composite_mode:
            self._refresh_composite()

    def _on_minimap_pan(self, scene_x, scene_y):
        self.canvas.centerOn(scene_x, scene_y)

    def _update_minimap_viewport(self):
        viewport_rect = self.canvas.mapToScene(self.canvas.viewport().rect()).boundingRect()
        # Use image bounds, not sceneRect (which includes Qt padding)
        if self.canvas._image_item:
            image_rect = self.canvas._image_item.boundingRect()
        else:
            image_rect = self.canvas.sceneRect()
        self.minimap.update_viewport(viewport_rect, image_rect)

    # -- View transforms (Phase 2D) --

    def flip_horizontal(self):
        t = self.canvas.transform()
        t *= QTransform(-1, 0, 0, 1, 0, 0)
        self.canvas.setTransform(t)

    def rotate_90(self):
        self.canvas.rotate(90)

    # -- Fix overlaps (Phase 4D) --

    def fix_overlaps(self, priority="later_wins"):
        from montaris.core.roi_ops import fix_overlaps
        with busy_cursor("Fixing overlaps...", self, log_as="tool.fix_overlaps"):
            fix_overlaps(self.layer_stack.roi_layers, priority)
            self.canvas.refresh_overlays()
        self.statusbar.showMessage(f"Fixed overlaps ({priority})")

    def _toggle_auto_overlap(self, checked):
        self._auto_overlap = checked

    def _on_theme_changed(self, action):
        key = action.data()
        app = QApplication.instance()
        if key == "dark":
            apply_dark_theme(app)
        elif key == "light":
            apply_light_theme(app)
        elif key == "system":
            apply_system_theme(app)
        self._refresh_themed_styles()

    def _refresh_themed_styles(self):
        """Re-apply all hardcoded CSS after a theme switch."""
        for lbl in self._themed_labels:
            lbl.setStyleSheet(_theme.section_header_style())
        for btn in self._themed_tb_btns:
            btn.setStyleSheet(_theme.toolbar_btn_style())
        _grp_ss = _theme.toolbar_group_style()
        for grp in self._toolbar_groups:
            grp.setStyleSheet(_grp_ss)
        _sep_c = '#555' if _theme.is_dark() else '#bbb'
        for sep in self._toolbar_seps:
            sep.setStyleSheet(f"color: {_sep_c};")
        self._right_collapse_btn.setStyleSheet(_theme.collapse_btn_style())
        self._left_toolbar.setStyleSheet(_theme.collapsed_toolbar_style())
        self._right_toolbar.setStyleSheet(_theme.collapsed_toolbar_style())
        self._move_hint.setStyleSheet(_theme.hint_style())
        self._ss_btn.setStyleSheet(_theme.screenshot_btn_style())
        # Refresh icon colors across the app
        if _HAS_QTA:
            from montaris.widgets.tool_panel import _QTA_ICONS
            color = '#dcdcdc' if _theme.is_dark() else '#333'
            # Collapsed sidebar tool actions
            for name, act in self._left_tool_actions.items():
                if name in _QTA_ICONS:
                    act.setIcon(qta.icon(_QTA_ICONS[name], color=color))
            # Collapse / expand header buttons
            self._right_collapse_btn.setIcon(qta.icon('fa6s.down-left-and-up-right-to-center', color=color))
            self._left_expand_act.setIcon(qta.icon('fa6s.up-right-and-down-left-from-center', color=color))
            # Refresh all registered menu/toolbar icons
            for widget, icon_name in self._icon_registry:
                widget.setIcon(qta.icon(icon_name, color=color))
        # Refresh child panels and canvas
        if hasattr(self, 'canvas'):
            self.canvas.refresh_theme()
        if hasattr(self, 'tool_panel'):
            self.tool_panel.refresh_theme()
        if hasattr(self, 'layer_panel'):
            self.layer_panel.refresh_theme()
        if hasattr(self, 'adjustments_panel'):
            self.adjustments_panel.refresh_theme()
        if hasattr(self, 'properties_panel'):
            self.properties_panel.refresh_theme()
        if hasattr(self, 'display_panel'):
            self.display_panel.refresh_theme()
        # Refresh toolbar sliders/spinboxes/combos
        _slider_ss = _theme.slider_style()
        _spin_ss = _theme.spinbox_style()
        self._tb_size_slider.setStyleSheet(_slider_ss)
        self._tb_size_spin.setStyleSheet(_spin_ss)
        self._global_opacity_slider.setStyleSheet(_slider_ss)
        self._global_opacity_spin.setStyleSheet(_spin_ss)
        self._doc_combo.setStyleSheet(_theme.combobox_style())
        _ch_ss = _theme.collapsible_header_style()
        for h in self._collapsible_headers:
            h.setStyleSheet(_ch_ss)
        # Refresh status bar labels
        self._student_label.setStyleSheet(_theme.student_label_style())
        self._tool_status_label.setStyleSheet(_theme.status_label_style())
        # Refresh peripheral widgets
        if hasattr(self, 'perf_monitor'):
            self.perf_monitor.refresh_theme()
        if hasattr(self, 'debug_console'):
            self.debug_console.refresh_theme()
        if hasattr(self, 'minimap'):
            self.minimap.refresh_theme()

    def _on_student_session_toggled(self, checked):
        self._student_session = checked
        self._student_label.setVisible(checked)
        self._student_label.setText("Student Session" if checked else "")
        if checked:
            self.toast.show("Student Session ON — exports save to import folder with adj_ prefix", "success")
        else:
            self.toast.show("Student Session OFF", "info")

    def _select_all_rois(self):
        visible = [r for r in self.layer_stack.roi_layers if r.visible]
        self.canvas._selection.select_all(visible)

    def _on_selection_count_changed(self, layers):
        count = len(layers)
        if count == 0:
            self.statusbar.showMessage("Selection cleared")
        elif count == 1:
            self.statusbar.showMessage(f"Selected: {layers[0].name}")
        else:
            self.statusbar.showMessage(f"Selected {count} ROIs")

    # -- Per-ROI undo (Phase 4E) --

    def layer_undo(self):
        layer = self.canvas._active_layer
        if layer and hasattr(layer, 'undo_stack'):
            if layer.undo_stack.undo():
                self.canvas.refresh_overlays()
                self.properties_panel.set_layer(layer)

    def layer_redo(self):
        layer = self.canvas._active_layer
        if layer and hasattr(layer, 'undo_stack'):
            if layer.undo_stack.redo():
                self.canvas.refresh_overlays()
                self.properties_panel.set_layer(layer)

    # -- File operations --

    def _last_dir(self):
        """Return the last used file dialog directory."""
        return self.settings.value("last_dir", "")

    def _update_last_dir(self, path):
        """Store the directory of *path* for next file dialog."""
        if path:
            d = os.path.dirname(path if isinstance(path, str) else path[0])
            if d:
                self.settings.setValue("last_dir", d)

    def open_image(self, paths=None):
        if not isinstance(paths, (list, tuple)):
            paths = None
        if paths is None:
            paths, _ = QFileDialog.getOpenFileNames(
                self, "Open Image(s)", self._last_dir(),
                "Image Files (*.tif *.tiff *.png *.jpg *.jpeg *.bmp);;All Files (*)",
            )
            if not paths:
                return
        if hasattr(self, '_canvas_grid') and self._canvas_grid.active_cell:
            self._canvas_grid.active_cell._initial_session_saved = False
        self._session_dir = None
        self._update_last_dir(paths)
        # Ask downsample once for the batch. For z-stacks, probe gives (Z,Y,X);
        # use Y*X. For plain images, read full array (matches prior behavior).
        first_probe = None
        try:
            first_probe = probe_tiff(paths[0])
        except Exception:
            first_probe = None
        if first_probe is not None:
            # Read Y and X by axis letter: a channels-first 'CYX' file has
            # shape (C, H, W), so shape[0] * shape[1] would be C * H.
            shp = first_probe['shape']
            ax = first_probe.get('axes') or ''
            if len(ax) == len(shp) and 'Y' in ax and 'X' in ax:
                h, w = shp[ax.index('Y')], shp[ax.index('X')]
            else:
                h = shp[-2] if len(shp) >= 2 else 0
                w = shp[-1] if len(shp) >= 1 else 0
            first_hw = h * w
        else:
            first_data = load_image(paths[0])
            first_hw = first_data.shape[0] * first_data.shape[1]
        ds_factor = 1
        if first_hw > 4_000_000:
            items = ["1x (Original)", "2x", "4x", "8x"]
            item, ok = QInputDialog.getItem(
                self, "Downsample", "Image is large. Choose downsample factor:",
                items, 0, False,
            )
            if ok and item != items[0]:
                ds_factor = int(item[0])
        skipped = []
        # Probe for z-stacks up-front so we can prompt once per batch.
        probes = {}
        z_probes = {}
        for path in paths:
            try:
                probe = probe_tiff(path)
            except Exception:
                probe = None
            probes[path] = probe
            if probe is not None and probe.get('is_zstack'):
                z_probes[path] = probe
        z_mode = None        # 'max' | 'slice' | 'synced' — chosen by user
        z_slice = 0
        z_apply_batch = False
        # Fresh sync-group id for synced-mode batches, so every doc created
        # below gets the same id and scrubs Z in lockstep. Minted lazily.
        sync_group_id = None
        if z_probes:
            first_path = next(iter(z_probes))
            probe = z_probes[first_path]
            dlg = ZStackImportDialog(
                self,
                filename=os.path.basename(first_path),
                n_slices=probe['n_slices'],
                batch=len(z_probes) > 1,
            )
            if dlg.exec() != QDialog.Accepted:
                return
            z_mode, z_slice, z_apply_batch = dlg.result_tuple
        # Documents of the last file with an explicit channel axis that loaded
        # as 2+ channels: they open merged in the composite view, as ImageJ
        # shows them (and only they, not other images that happen to be open).
        auto_channels = []
        n_start = len(self._documents)
        previously_checked = set(self.display_panel.get_active_channels())
        # Z-sync group ids for this batch come from one counter, so an id
        # handed to a file whose channels were all skipped is never reused.
        next_group_id = self._mint_z_sync_group_id()
        with busy_cursor("Loading image...", self, log_as="io.open_image"):
            for path in paths:
                try:
                    if path in z_probes and (z_apply_batch or path == next(iter(z_probes))):
                        mode = z_mode
                        slice_idx = z_slice
                    elif path in z_probes:
                        # Non-batch mode: prompt per file for remaining z-stacks
                        probe = z_probes[path]
                        dlg = ZStackImportDialog(
                            self, filename=os.path.basename(path),
                            n_slices=probe['n_slices'], batch=False,
                        )
                        if dlg.exec() != QDialog.Accepted:
                            continue
                        mode, slice_idx, _ = dlg.result_tuple
                    else:
                        mode = None
                        slice_idx = 0
                    channels = self._channels_from_path(path, mode, slice_idx)
                    if mode == 'synced':
                        if sync_group_id is None:
                            sync_group_id = next_group_id
                            next_group_id += 1
                        doc_group = sync_group_id
                    elif mode is not None and len(channels) > 1:
                        # Slice / Max import of a multi-channel stack: its
                        # channels still scrub Z together, or the composite
                        # would show different planes of one sample.
                        doc_group = next_group_id
                        next_group_id += 1
                    else:
                        doc_group = None
                    # The documents map one-to-one onto the file's C axis:
                    # its channels, which get their ImageJ colours and
                    # display ranges (when the file has them).
                    probe = probes.get(path) or {}
                    channel_file = probe.get('n_channels', 1) == len(channels) >= 2
                    display = self._file_channel_display(path) if channel_file else None
                    if display is None or len(display) != len(channels):
                        display = [{'color': None, 'range': None}] * len(channels)
                    n_before = len(self._documents)
                    for (name, data, volume), ch in zip(channels, display):
                        active_z = 0
                        if mode == 'slice' and volume is not None:
                            active_z = max(0, min(volume.shape[0] - 1, int(slice_idx)))
                        self._load_single_channel(
                            name, data, ds_factor, skipped,
                            image_path=path, volume_data=volume,
                            z_sync_group=doc_group, tint_color=ch['color'],
                            display_range=ch['range'], active_z=active_z,
                        )
                    # Merge only when the channels really loaded (not all
                    # skipped for a size mismatch).
                    if channel_file and len(self._documents) - n_before >= 2:
                        auto_channels = list(range(n_before, len(self._documents)))
                except Exception as e:
                    QMessageBox.critical(self, "Error", f"Failed to load {os.path.basename(path)}:\n{e}")
        if skipped:
            QMessageBox.warning(
                self, "Dimension Mismatch",
                f"Skipped {len(skipped)} image(s) with different dimensions:\n"
                + "\n".join(skipped),
            )
        n = len(self._documents)
        if n > 1:
            self.toast.show(f"Loaded {n} images in stack", "success")
        # Every _load_single_channel above drew its channel alone and ticked
        # every channel box. Composite View already on: keep the user's ticks,
        # add the new documents and merge again, before any folder prompt.
        names = [d.name for d in self._documents]
        if self._composite_mode and n > n_start:
            self.display_panel.set_channels(
                names, previously_checked | set(range(n_start, n)))
            with busy_cursor("Merging channels...", self, log_as="display.composite"):
                self._refresh_composite()

        # Auto-load instructions file from the same folder
        folder = os.path.dirname(paths[0])
        self._auto_load_instructions(folder)

        # Auto-detect ROI ZIP in the same folder
        self._auto_detect_roi_zip(folder)

        # Auto-detect previous sessions
        self._auto_detect_session(folder)

        # Switch Composite View on for the channels of a channel file that
        # just loaded, and only those. Done after the detectors above, which
        # look at the last-loaded document as they always have.
        if auto_channels and not self._composite_mode:
            self.display_panel.set_channels(names, set(auto_channels))
            if self._active_doc_index not in auto_channels:
                target = self._documents[auto_channels[-1]]
                outgoing = self._active_document()
                if outgoing is not None and outgoing.image_path != target.image_path:
                    # A session restored above belongs to the outgoing image;
                    # the next Save Progress must not write this one over it.
                    self._session_dir = None
                # Make a merged channel the one the sliders and Tint act on.
                self._doc_combo.setCurrentIndex(auto_channels[-1])
            # Colours as saved in the file (a mode such as First Channel left
            # from earlier would show one grey channel).
            combo = self.display_panel.mode_combo
            combo.blockSignals(True)
            combo.setCurrentIndex(combo.findData(DisplayMode.FALSE_COLOR))
            combo.blockSignals(False)
            self._compositor.mode = DisplayMode.FALSE_COLOR
            with busy_cursor("Merging channels...", self, log_as="display.composite"):
                self.display_panel.composite_cb.setChecked(True)
        if not self._composite_mode:
            # Single view: each _load_single_channel above cached its
            # channel's uint8 display copy; keep only the active one's.
            self._drop_inactive_display_caches()

    def _open_view_3d(self):
        """Toggle the central area between the 2D canvas and the 3D panel.

        Entering 3D builds a fresh View3DPanel from the loaded volumes and
        restores any camera/mode state captured on the previous exit.
        Leaving 3D captures that state, releases the GL resources, and drops
        the panel so volume textures are freed.
        """
        from montaris.widgets.view_3d import (
            View3DPanel, VISPY_AVAILABLE, channels_from_documents,
        )
        # Leaving 3D — tear down and return to 2D
        if self._view3d_panel is not None:
            self._teardown_view_3d(capture_state=True)
            return

        # Entering 3D — validate, build, and show
        if not VISPY_AVAILABLE:
            QMessageBox.information(
                self, "3D view unavailable",
                "The 3D viewer needs the optional 'vispy' package.\n\n"
                "Install it with:\n    pip install vispy\n\nThen restart Montaris-X.",
            )
            return
        channels = channels_from_documents(self._documents)
        if not channels:
            QMessageBox.information(
                self, "No 3D data",
                "No z-stack volumes loaded. Open one or more z-stack TIFFs first.",
            )
            return
        # Freeze repaints across the swap so Wayland doesn't show a bare
        # QMainWindow frame while vispy is wiring up its GL surface.
        self.setUpdatesEnabled(False)
        try:
            panel = View3DPanel(
                self._central_stack, channels=channels, documents=self._documents,
            )
            panel.label_added.connect(self._on_3d_label_added)
            panel.undo_pushed.connect(self._on_3d_undo_pushed)
            self._view3d_panel = panel
            self._central_stack.addWidget(panel)
            self._central_stack.setCurrentWidget(panel)
            # Release V/E/P/R etc. so the 3D panel's widget-scoped shortcuts
            # can fire without fighting the ToolPanel's window-scoped ones.
            self.tool_panel.suspend_tool_shortcuts()
            # Carry the LayerPanel's current selection into the new panel so
            # a paint stroke right after opening extends the selected ROI.
            sel = self.canvas._active_layer
            is_volume = getattr(sel, 'is_volume', False)
            lid = getattr(sel, 'label_id', None) if is_volume else None
            panel.set_active_volume_roi_id(
                lid, doc=getattr(sel, '_doc', None) if is_volume else None)

            # Filter the sidebar to 3D ROIs only so 2D-only ROIs don't show
            # up as dead rows while the 3D viewer is active, and grey the 3D
            # ROIs of channels the 3D view does not show or edit.
            self.layer_panel.set_3d_mode(True, edit_doc=panel.edit_doc_if_several())
        finally:
            self.setUpdatesEnabled(True)
        # Heavy GPU upload happens on the next event-loop tick (deferred
        # inside View3DPanel). Run it under busy_cursor so the pointer
        # reflects the wait and queued dock clicks drain predictably.
        with busy_cursor("Preparing 3D view...", self, log_as="view.open_3d"):
            QApplication.processEvents()
        if self._view3d_saved_state is not None:
            panel.apply_state(self._view3d_saved_state)
        self._view3d_btn.setText(" Back to 2D")
        self._view3d_btn.setToolTip("Return to the 2D canvas (releases 3D VRAM)")

    def _teardown_view_3d(self, *, capture_state: bool):
        """Dismount View3DPanel, release GL, and restore 2D chrome.

        Centralised so ``close_image`` and the normal 3D toggle share the
        same teardown path. ``capture_state=True`` saves the camera/mode
        snapshot for a later re-entry; ``False`` drops it (image closed,
        no meaningful state to restore into a different volume).
        """
        panel = self._view3d_panel
        if panel is None:
            return
        if capture_state:
            try:
                self._view3d_saved_state = panel.capture_state()
            except Exception:
                self._view3d_saved_state = None
        else:
            self._view3d_saved_state = None
        self._central_stack.setCurrentIndex(0)
        self._central_stack.removeWidget(panel)
        try:
            panel.release_gl()
        finally:
            panel.deleteLater()
            self._view3d_panel = None
        self.layer_panel.set_3d_mode(False)
        self.tool_panel.restore_tool_shortcuts()
        self._view3d_btn.setText(" View in 3D")
        self._view3d_btn.setToolTip("Open a 3D volume view of any loaded z-stacks")

    def _select_roi_layer(self, layer):
        """Select ``layer`` in the LayerPanel and force-sync downstream state.

        Qt's ``setCurrentRow`` is a no-op when the row is already current
        (e.g. LayerPanel.refresh restored the same row number), so relying
        on the ``currentRowChanged`` signal alone drops the sync in
        legitimate cases — most visibly, a second import that lands on the
        previously-selected row leaves ``_active_volume_roi_id`` pointing
        at a wrapper whose labels_meta entry was just replaced.

        Pass ``None`` to clear the selection (empty import, etc.). The list
        widget row update is still attempted for visual feedback; the
        downstream sync runs unconditionally.
        """
        lw = self.layer_panel.list_widget
        if layer is None:
            lw.setCurrentRow(-1)
        else:
            try:
                roi_idx = self.layer_stack.roi_layers.index(layer)
            except ValueError:
                roi_idx = None
            if roi_idx is not None:
                row = self.layer_panel.row_for_roi_index(roi_idx)
                if row >= 0:
                    lw.setCurrentRow(row)
        self._on_layer_selected(layer)

    def _on_3d_label_added(self, doc, label_id):
        """Mirror a newly-created 3D label into the 2D LayerStack.

        The 3D viewer writes voxels into ``doc.labels_3d``; this handler
        adds a :class:`VolumeROILayer` to ``layer_stack.roi_layers`` so the
        LayerPanel shows the ROI like any other. The wrapper is lightweight
        — all storage stays in the shared labels volume.
        """
        from montaris.layers import VolumeROILayer
        # Assign a distinct color from the layer stack's palette so Fill
        # clicks keep producing visually-separable ROIs.
        color = self.layer_stack.next_color()
        doc.labels_meta[label_id]["color"] = color
        wrapper = VolumeROILayer(doc, label_id)
        self.layer_stack.roi_layers.append(wrapper)
        self.layer_stack.changed.emit()
        # LayerPanel doesn't subscribe to layer_stack.changed; the rest of
        # MontarisApp calls refresh() explicitly after every roi_layers
        # mutation, so do the same here or the new 3D ROI won't show up.
        self.layer_panel.refresh()
        # Auto-select the new ROI so the next paint/fill stroke extends it
        # (napari parity: selected_label sticks to what was last painted).
        self._select_roi_layer(wrapper)
        # Keep the 3D overlay's colormap in sync with the assigned color.
        if self._view3d_panel is not None:
            self._view3d_panel.refresh_labels()

    def _on_3d_undo_pushed(self, command):
        """Route a 3D viewer undo command onto the app's UndoStack."""
        self.undo_stack.push(command)

    def export_volume_labels(self):
        """Save ``doc.labels_3d`` as a uint16 multi-page TIFF + sidecar JSON.

        The TIFF is napari- and Fiji-compatible; the JSON records names and
        colors so Montaris round-trips losslessly. Prompts the user when no
        active document has a labels volume attached (no 3D ROIs to export).
        """
        # Prefer the active doc, but only the 3D viewer's primary doc in a
        # synced-mode batch actually holds labels_3d — sibling channel docs
        # share the volume but not the labels. Fall back to whichever doc
        # has a populated labels volume.
        active = self._active_document()
        candidates = []
        if active is not None:
            candidates.append(active)
        if self._documents:
            candidates.extend(d for d in self._documents if d is not active)
        doc = next(
            (d for d in candidates
             if getattr(d, 'labels_3d', None) is not None
             and getattr(d, 'labels_meta', {})),
            None,
        )
        if doc is None:
            QMessageBox.information(
                self, "No 3D ROIs",
                "No document has 3D ROIs yet. Use the 3D viewer's Fill or "
                "Paint tools to create some first.",
            )
            return
        default = os.path.join(self._last_dir(), f"{doc.name}_labels.tif")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export 3D ROIs", default,
            "Labels TIFF (*.tif *.tiff);;All Files (*)",
        )
        if not path:
            return
        self._update_last_dir(path)
        try:
            from montaris.io.volume_labels import save_volume_labels
            tiff_out, sidecar_out = save_volume_labels(
                path, doc.labels_3d, doc.labels_meta,
            )
        except Exception as e:  # noqa: BLE001 — user-visible
            QMessageBox.warning(self, "Export failed", str(e))
            return
        self.toast.show(
            f"Exported 3D ROIs → {tiff_out.name} (+ {sidecar_out.name})",
            "success",
        )

    def import_volume_labels(self):
        """Load a labels TIFF + sidecar into the target volume document.

        When the 3D viewer is open, targets its ``_primary_doc`` so imported
        labels land on the doc the wand/paint tools actually edit — the
        panel picks ``_primary_doc`` once at construction as the first
        volume doc and never changes it, so importing into the combo's
        "active" doc can silently desync (wand refuses, or worse writes
        into the wrong doc on id collision). With no 3D panel open, we
        prefer the active doc and fall back to the first volume doc.
        Any existing ``labels_3d`` on the target is replaced wholesale
        along with its meta; stale :class:`VolumeROILayer` wrappers in the
        layer stack are dropped and fresh ones created from the imported
        labels.
        """
        doc = None
        if self._view3d_panel is not None:
            doc = getattr(self._view3d_panel, '_primary_doc', None)
        if doc is None:
            active = self._active_document()
            doc = active if (active is not None
                             and getattr(active, 'volume_data', None) is not None) else None
        if doc is None:
            doc = next(
                (d for d in self._documents
                 if getattr(d, 'volume_data', None) is not None),
                None,
            )
        if doc is None:
            QMessageBox.information(
                self, "No z-stack loaded",
                "3D labels can only attach to a z-stack document. Open a "
                "z-stack first.",
            )
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Import 3D ROIs", self._last_dir(),
            "Labels TIFF (*.tif *.tiff);;All Files (*)",
        )
        if not path:
            return
        self._update_last_dir(path)
        # Labels TIFFs can be 100s of MB; the tifffile read alone is a few
        # seconds. Show a slim progress bar so the UI doesn't look frozen.
        # Prefer the 3D panel's bar when it's open (it covers the doc being
        # imported into); otherwise fall back to the 2D canvas bar.
        canvas_bar = getattr(self.canvas, '_progress_bar', None)
        use_panel_bar = self._view3d_panel is not None
        use_canvas_bar = (not use_panel_bar) and canvas_bar is not None
        if use_panel_bar:
            self._view3d_panel.show_progress()
        elif use_canvas_bar:
            canvas_bar.setRange(0, 0)
            canvas_bar.show()
            QApplication.processEvents()
        def _dismiss_progress():
            # Hide the busy bar before blocking on a modal warning so the
            # dialog doesn't layer on top of a "still working" indicator.
            if use_panel_bar and self._view3d_panel is not None:
                self._view3d_panel.hide_progress()
            elif use_canvas_bar and canvas_bar is not None:
                canvas_bar.hide()

        try:
            try:
                from montaris.io.volume_labels import load_volume_labels
                labels, meta = load_volume_labels(path)
            except Exception as e:  # noqa: BLE001 — user-visible
                _dismiss_progress()
                QMessageBox.warning(self, "Import failed", str(e))
                return
            if labels.shape != doc.volume_data.shape:
                _dismiss_progress()
                QMessageBox.warning(
                    self, "Shape mismatch",
                    f"Labels volume {labels.shape} does not match document "
                    f"'{doc.name}' volume {doc.volume_data.shape}.",
                )
                return

            # Drop stale volume wrappers tied to THIS doc. Other docs' 3D
            # ROIs stay so a per-doc import doesn't nuke neighbouring
            # volumes.
            from montaris.layers import VolumeROILayer
            # Synced-mode channels share the same ``volume_data`` ndarray
            # across multiple docs. Only ``_primary_doc`` is rendered by
            # the 3D view, but sibling docs can still carry stale
            # ``labels_3d`` / ``labels_meta`` (older session or a prior
            # non-primary import). Leaving them in place would leak via
            # export/save and show as ghost rows in the LayerPanel. Clear
            # siblings that share the same underlying array.
            siblings = [
                d for d in self._documents
                if d is not doc
                and getattr(d, 'volume_data', None) is doc.volume_data
            ]
            for sib in siblings:
                self.layer_stack.roi_layers = [
                    r for r in self.layer_stack.roi_layers
                    if not (getattr(r, 'is_volume', False)
                            and getattr(r, '_doc', None) is sib)
                ]
                self.undo_stack.purge_for_doc(sib)
                sib.labels_3d = None
                sib.labels_meta = {}
                sib.labels_next_id = 1
            self.layer_stack.roi_layers = [
                r for r in self.layer_stack.roi_layers
                if not (getattr(r, 'is_volume', False)
                        and getattr(r, '_doc', None) is doc)
            ]
            # Undo entries whose patches were sized for the *previous*
            # labels volume of this doc would either explode on a shape
            # mismatch or silently scribble over the freshly imported
            # data. Drop them.
            self.undo_stack.purge_for_doc(doc)
            doc.labels_3d = labels
            doc.labels_meta = dict(meta)
            doc.labels_next_id = (max(meta.keys()) + 1) if meta else 1
            # Mirror each imported label as a VolumeROILayer so the
            # LayerPanel sees it.
            first_imported = None
            for lid in sorted(meta.keys()):
                wrapper = VolumeROILayer(doc, int(lid))
                self.layer_stack.roi_layers.append(wrapper)
                if first_imported is None:
                    first_imported = wrapper
            self.layer_stack.changed.emit()
            self.layer_panel.refresh()
            if self._view3d_panel is not None:
                self._view3d_panel.refresh_labels()
            # Auto-select the first imported 3D ROI so wand/paint/erase
            # have an active label id to write into. ``_select_roi_layer``
            # force-syncs even when the list widget row happens to match
            # the previously-selected one (second import over the same row
            # would otherwise leave ``_active_volume_roi_id`` pointing at
            # a replaced meta entry). Empty imports explicitly clear the
            # stale selection.
            self._select_roi_layer(first_imported)
            self.toast.show(
                f"Imported {len(meta)} 3D ROI(s) from {os.path.basename(path)} "
                f"→ {doc.name}",
                "success",
            )
        finally:
            if use_panel_bar and self._view3d_panel is not None:
                self._view3d_panel.hide_progress()
            elif use_canvas_bar and canvas_bar is not None:
                canvas_bar.hide()

    def flatten_volume_labels_to_2d(self):
        """Convert each 3D ROI into a per-Z stack of 2D ``ROILayer`` items.

        Names are ``{label_name}_z{z:03d}``; empty slices are skipped. The
        resulting 2D ROIs round-trip through the existing ImageJ-ZIP export
        path. The 3D wrappers themselves are left in place so the user can
        still scrub Z in the 2D bridge view.
        """
        doc = self._active_document()
        if doc is None or getattr(doc, 'labels_3d', None) is None \
                or not getattr(doc, 'labels_meta', {}):
            QMessageBox.information(
                self, "No 3D ROIs",
                "The active document has no 3D ROIs to flatten.",
            )
            return
        from montaris.layers import ROILayer
        labels = doc.labels_3d
        Z, Y, X = labels.shape
        added = 0
        for lid, meta in sorted(doc.labels_meta.items()):
            for z in range(Z):
                slice_mask = (labels[z] == lid)
                if not slice_mask.any():
                    continue
                roi = ROILayer(
                    f"{meta.get('name', f'3D ROI {lid}')}_z{z:03d}",
                    X, Y, color=tuple(meta.get('color', (255, 0, 0))),
                )
                roi.mask = slice_mask.astype(np.uint8)
                roi.opacity = int(meta.get('opacity', 128))
                roi.visible = bool(meta.get('visible', True))
                self.layer_stack.roi_layers.append(roi)
                added += 1
        self.layer_stack.changed.emit()
        self.layer_panel.refresh()
        self.canvas.refresh_overlays()
        self.toast.show(
            f"Flattened {len(doc.labels_meta)} 3D ROI(s) → {added} 2D slice(s)",
            "success",
        )

    def _channels_from_path(self, path, z_mode, z_slice):
        """Return list of (name, data_2d, volume_or_None) for a given file path.

        z_mode is one of 'max', 'slice', 'synced', or None for non-z-stack
        files. The 3D volume is attached to every channel tuple produced from a
        z-stack so the 3D viewer can access it regardless of which 2D projection
        was chosen.

        ``'synced'`` returns one channel per file-level channel, using the first
        slice as the 2D representation. The caller is responsible for assigning
        a shared ``z_sync_group`` so all loaded docs scrub Z together.

        Multi-channel volumetric TIFFs (``CZYX``/``TZYX``) are split into one
        entry per channel/timepoint — each gets its own ``MontageDocument``
        with its own ``volume_data``, matching how separate-file channels
        are treated elsewhere.
        """
        from montaris.io.image_io import load_volume_channels
        stem = os.path.splitext(os.path.basename(path))[0]
        if z_mode is None:
            return [(name, data, None) for name, data in load_image_stack(path)]
        channels = load_volume_channels(path)
        results = []
        for suffix, volume in channels:
            base = f"{stem}{suffix}"
            if z_mode == 'slice':
                z = max(0, min(volume.shape[0] - 1, int(z_slice)))
                results.append((f"{base}_z{z}", volume[z], volume))
            elif z_mode == 'synced':
                results.append((base, volume[0], volume))
            else:  # 'max' or fallback
                results.append((base, max_projection(volume, axis=0), volume))
        return results

    @staticmethod
    def _adjustment_source(layer):
        """The pixels the adjustment table is applied to, for Smart Auto,
        Quick Boost and the contrast pivot: a 2D channel's uint8 display copy
        (which honours its ImageJ range), or the raw data of a colour image."""
        if layer is None:
            return None
        from montaris.core.display_modes import layer_display_uint8
        return layer_display_uint8(layer) if layer.data.ndim == 2 else layer.data

    @staticmethod
    def _file_channel_display(path):
        """Per-channel ImageJ colour and range, or None (see tiff_channel_display)."""
        try:
            return tiff_channel_display(path)
        except Exception:
            return None

    def _mint_z_sync_group_id(self):
        """Return an unused z_sync_group id (1 + current max)."""
        existing = [
            getattr(d, 'z_sync_group', None) for d in self._documents
            if getattr(d, 'z_sync_group', None) is not None
        ]
        return (max(existing) + 1) if existing else 1

    def _load_single_channel(self, name, data, ds_factor, skipped, image_path=None, volume_data=None, z_sync_group=None, tint_color=None, display_range=None, active_z=0):
        """Load one image/channel into the image stack.

        ``tint_color`` is the channel's (R, G, B) display colour, e.g. from
        an ImageJ LUT; None shows it grey (and default-coloured in composite).
        ``display_range`` is the (low, high) raw range shown black..white,
        e.g. ImageJ's saved one; None stretches the image's own min..max.
        ``active_z`` is the plane of ``volume_data`` that ``data`` shows.
        """
        if self._flip_on_load_act.isChecked():
            data = np.flip(data, axis=1).copy()
            if volume_data is not None and volume_data.ndim == 3:
                volume_data = np.flip(volume_data, axis=2).copy()
        if self._rotate_on_load_act.isChecked():
            data = np.rot90(data, k=-1).copy()
            if volume_data is not None and volume_data.ndim == 3:
                volume_data = np.rot90(volume_data, k=-1, axes=(1, 2)).copy()
        original_shape = data.shape
        if ds_factor > 1:
            data = data[::ds_factor, ::ds_factor]

        # Validate dimensions match existing stack
        cur = self.layer_stack.image_layer
        if cur is not None and data.shape[:2] != cur.data.shape[:2]:
            skipped.append(f"{name} ({data.shape[1]}x{data.shape[0]})")
            return

        self._save_current_document()
        # The new doc becomes active with its own downsample factor (saved
        # into it below, and used for Z planes and ROI export upscaling).
        self._downsample_factor = ds_factor
        new_layer = ImageLayer(name, data)
        new_layer.display_range = display_range
        # The new doc becomes active: show it in its own tint and with its
        # own (neutral) adjustments, not the previous doc's.
        self.canvas.set_tint_color(tint_color)
        self._set_live_adjustments(ImageAdjustments())

        if cur is not None:
            # Same dimensions — add to stack, keep ROIs
            self.layer_stack.image_layer = new_layer
            self.layer_panel.update_image_row()
            self.canvas.refresh_image()
        else:
            # First image — set image, preserve any existing ROIs
            has_rois = bool(self.layer_stack.roi_layers)
            if has_rois:
                self.layer_stack.image_layer = new_layer
                self.layer_stack.changed.emit()
            else:
                self.canvas._selection.clear()
                self.canvas._active_layer = None
                self.layer_stack.set_image(new_layer)
            self.canvas.refresh_image()
            self.canvas.fit_to_window()
            self.layer_panel.refresh()

        self.undo_stack.clear()
        self.minimap.set_image(data)
        self._update_minimap_viewport()
        self.adjustments_panel.set_image_data(self._adjustment_source(new_layer))

        doc = MontageDocument(
            name=name,
            image_layer=new_layer,
            downsample_factor=ds_factor,
            original_shape=original_shape,
            image_path=image_path,
            volume_data=volume_data,
            volume_axes='ZYX' if volume_data is not None else None,
            z_sync_group=z_sync_group,
            tint_color=tint_color,
            active_z=active_z,
        )
        self._documents.append(doc)
        self._active_doc_index = len(self._documents) - 1
        self._doc_combo.blockSignals(True)
        self._doc_combo.addItem(doc.name)
        self._doc_combo.setCurrentIndex(self._active_doc_index)
        self._doc_combo.blockSignals(False)

        self._update_tint_btn()
        self._update_display_channels()
        self._update_z_slider_visibility()
        self.toast.show(f"Loaded: {name}  {data.shape}", "success")

    def _update_display_channels(self):
        """Update display panel channel list from loaded documents."""
        names = [doc.name for doc in self._documents]
        self.display_panel.set_channels(names)
        if len(names) >= 2:
            self._auto_expand_display_settings()

    def _auto_expand_display_settings(self):
        """Expand the Display Settings collapsible the first time it's useful.

        Runs at most once per session; after the user has seen the panel open
        we respect whatever collapsed state they leave it in.
        """
        if self._display_settings_auto_expanded:
            return
        header = getattr(self, '_display_settings_header', None)
        panel = getattr(self, '_display_settings_panel', None)
        title = getattr(self, '_display_settings_title', 'Display Settings')
        if header is None or panel is None:
            return
        if not panel.isVisible():
            panel.setVisible(True)
            header.setText(f"\u25BC  {title}")
        self._display_settings_auto_expanded = True

    def close_image(self):
        """Close the current image, prompting user about ROIs."""
        if self.layer_stack.image_layer is None:
            return
        if hasattr(self, '_canvas_grid') and self._canvas_grid.active_cell:
            self._canvas_grid.active_cell._initial_session_saved = False
        self._session_dir = None

        # If the 3D panel is up, tear it down BEFORE clearing documents so
        # it releases GL and drops its per-doc references instead of being
        # left holding handles to documents that no longer exist.
        if self._view3d_panel is not None:
            self._teardown_view_3d(capture_state=False)

        clear_rois = False
        if self.layer_stack.roi_layers:
            from montaris.widgets.alert_modal import AlertModal
            result = AlertModal.confirm(
                self, "Close Image(s)",
                "You have ROIs. What would you like to do?",
                ["Save ROIs && Clear All", "Keep ROIs", "Cancel"],
            )
            if result == "Cancel" or result is None:
                return
            if result == "Save ROIs && Clear All":
                self.export_all_rois_zip()
                clear_rois = True

        # Clear image
        self.layer_stack.image_layer = None
        self.canvas.refresh_image()
        self.minimap.set_image(None)
        self.adjustments_panel.set_image_data(None)
        self._documents.clear()
        self._active_doc_index = -1
        self._doc_combo.blockSignals(True)
        self._doc_combo.clear()
        self._doc_combo.blockSignals(False)
        self._cancel_deferred_composite()
        self._composite_mode = False
        self.display_panel.composite_cb.setChecked(False)
        self._update_display_channels()
        self.undo_stack.clear()

        if clear_rois:
            self.canvas._selection.clear()
            self.layer_stack.roi_layers.clear()
            self.layer_stack._color_index = 0
            self.canvas._active_layer = None
            self.properties_panel.set_layer(None)

        self.canvas.refresh_overlays()
        self.layer_panel.refresh()
        self.setWindowTitle("Montaris-X")
        self.statusbar.showMessage("Image closed" + (" (ROIs kept)" if not clear_rois else ""))

    def load_rois(self):
        if self.layer_stack.image_layer is None:
            QMessageBox.information(self, "Info", "Load an image first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Load ROI Set", self._last_dir(),
            "ROI Files (*.npz);;All Files (*)",
        )
        if path:
            self._update_last_dir(path)
            try:
                with busy_cursor("Loading ROIs...", self, log_as="io.load_rois"):
                    rois = load_roi_set(path)
                    n = len(rois)
                    progress = None
                    if n > 5:
                        progress = QProgressDialog("Loading ROIs…", None, 0, n + 1, self)
                        progress.setWindowModality(Qt.WindowModal)
                        progress.setMinimumDuration(0)
                        progress.show()
                        QApplication.processEvents()
                    for i, roi in enumerate(rois):
                        self.layer_stack.add_roi(roi)
                        if progress:
                            progress.setValue(i + 1)
                    self._auto_fit_rois()
                    if progress:
                        progress.setLabelText("Rendering ROIs…")
                        progress.setValue(n)
                    self.canvas.refresh_overlays()
                    self.layer_panel.refresh()
                    if progress:
                        progress.close()
                self.statusbar.showMessage(f"Loaded {len(rois)} ROIs from {path}")
                QTimer.singleShot(0, lambda: self.layer_stack.compress_inactive(self.canvas._active_layer))
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load ROIs:\n{e}")

    def save_rois(self):
        if not self.layer_stack.roi_layers:
            QMessageBox.information(self, "Info", "No ROIs to save.")
            return
        self._flatten_roi_offsets()
        resolution = self._ask_export_resolution()
        if resolution is None:
            return
        upscale = resolution == "original"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save ROI Set", os.path.join(self._last_dir(), "rois.npz"),
            "NumPy Archive (*.npz);;All Files (*)",
        )
        if path:
            self._update_last_dir(path)
            try:
                n = len(self.layer_stack.roi_layers)
                progress = QProgressDialog("Saving ROIs (compressing)...", None, 0, n, self)
                progress.setWindowModality(Qt.WindowModal)
                progress.setMinimumDuration(0)
                _last_pe = [time.monotonic()]

                def _on_progress(i):
                    progress.setValue(i)
                    _last_pe[0] = should_process_events(_last_pe[0])

                mt = self._upscale_mask_if_needed if upscale else None
                with busy_cursor("Saving ROIs...", self, log_as="io.save_rois"):
                    save_roi_set(path, self.layer_stack.roi_layers, progress_callback=_on_progress, mask_transform=mt)
                progress.close()
                self.toast.show(f"Saved {len(self.layer_stack.roi_layers)} ROI(s)", "success")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save ROIs:\n{e}")

    def _flatten_roi_offsets(self):
        """Flatten all layer offsets before export/save operations."""
        with busy_cursor("Flattening offsets...", self, log_as="tool.flatten_offsets"):
            _last_pe = time.monotonic()
            for roi in self.layer_stack.roi_layers:
                roi.flatten_offset()
                _last_pe = should_process_events(_last_pe)
        self._on_edit_recorded(None)     # flattening clips off-canvas pixels

    # ── Session save / restore ──────────────────────────────────────

    def save_session_progress(self):
        """Save all ROIs as ImageJ .roi files in a timestamped session folder."""
        doc = self._documents[self._active_doc_index] if self._documents else None
        # Collect every doc that carries labels_3d — not just the active one.
        # In a synced-mode batch this is usually just the 3D viewer's primary,
        # but two independent z-stacks in the same session each have their
        # own labels volume that must round-trip.
        labeled_docs = [
            d for d in (self._documents or [])
            if getattr(d, 'labels_3d', None) is not None
            and bool(getattr(d, 'labels_meta', {}))
        ]
        has_volume_labels = bool(labeled_docs)

        if not self.layer_stack.roi_layers and not has_volume_labels:
            self.toast.show("No ROIs to save", "warning")
            return
        if self.layer_stack.image_layer is None:
            self.toast.show("No image loaded", "warning")
            return

        # Determine image directory
        image_path = doc.image_path if doc and doc.image_path else None
        if image_path:
            image_dir = os.path.dirname(image_path)
            stem = os.path.splitext(os.path.basename(image_path))[0]
        else:
            image_dir = self._last_dir()
            stem = doc.name if doc else "untitled"
            if not image_dir:
                self.toast.show("No directory to save session", "warning")
                return

        # Flatten offsets before snapshotting
        self._flatten_roi_offsets()

        # Snapshot ROI data on main thread — crop to bbox to avoid
        # decompressing full masks (which would spike memory for 100+ ROIs)
        from montaris.io.session import build_session_folder_name, get_base_stem
        snapshots = []
        for roi in self.layer_stack.roi_layers:
            # VolumeROILayers are persisted through the labels.tif volume
            # below, not as per-slice .roi files — skip them here so we
            # don't accidentally materialise a 2D contour from a 3D ROI.
            if getattr(roi, 'is_volume', False):
                continue
            bbox = roi.get_bbox()
            if bbox is None:
                continue  # skip empty masks
            # get_mask_crop works on compressed ROIs without full decompression
            crop = roi.get_mask_crop(bbox).copy()
            snapshots.append({
                'crop': crop,
                'name': roi.name,
                'color': list(roi.color),
                'opacity': roi.opacity,
                'bbox': bbox,
            })

        # Recompress ROIs that were decompressed during snapshotting
        _ls = self.layer_stack
        _cv = self.canvas
        QTimer.singleShot(0, lambda: _ls.compress_inactive(_cv._active_layer))

        if not snapshots and not has_volume_labels:
            self.toast.show("All ROIs are empty — nothing to save", "warning")
            return

        if self._session_dir and os.path.isdir(self._session_dir):
            session_dir = self._session_dir
        else:
            folder_name = build_session_folder_name(stem)
            session_dir = os.path.join(image_dir, folder_name)
            self._session_dir = session_dir
        ds_factor = doc.downsample_factor if doc else 1
        original_shape = doc.original_shape if doc else None
        img = self.layer_stack.image_layer
        canvas_shape = list(img.data.shape[:2]) if img else None
        channel_names = [d.name for d in self._documents]
        base_stem = get_base_stem(stem)

        volume_label_count = sum(
            len(d.labels_meta) for d in labeled_docs
        ) if has_volume_labels else 0

        meta = {
            'version': 1,
            'timestamp': datetime.now().isoformat(),
            'image_stem': base_stem,
            'image_path': image_path or '',
            'downsample_factor': ds_factor,
            'original_shape': list(original_shape) if original_shape else None,
            'canvas_shape': canvas_shape,
            'channel_names': channel_names,
            'roi_count': len(snapshots) + volume_label_count,
            'roi_names': [s['name'] for s in snapshots],
            'roi_colors': [s['color'] for s in snapshots],
            'roi_opacities': [s['opacity'] for s in snapshots],
        }

        volume_labels_arg = None
        if has_volume_labels:
            import copy as _copy
            # Copy each labels array so the worker writes a stable snapshot
            # even if the user paints into labels_3d while the save is
            # in-flight. Meta is small so deep-copying it is cheap.
            volume_labels_arg = [
                (d.name, d.labels_3d.copy(), _copy.deepcopy(d.labels_meta))
                for d in labeled_docs
            ]

        self.toast.show("Saving session...", "info")

        from montaris.core.workers import get_pool
        future = get_pool().submit(
            _save_session_from_snapshots, session_dir, snapshots, meta,
            volume_labels_arg,
        )

        n_saved = len(snapshots) + volume_label_count

        def _poll_save():
            if not future.done():
                QTimer.singleShot(100, _poll_save)
                return
            try:
                future.result()
                self.toast.show(f"Session saved ({n_saved} ROIs)", "success")
            except Exception as exc:
                self.toast.show(f"Session save failed: {exc}", "error")

        QTimer.singleShot(100, _poll_save)

    def save_all_grid_sessions(self):
        """Save session progress for every grid cell that has content."""
        if not hasattr(self, '_canvas_grid'):
            self.save_session_progress()
            return

        # Persist live state so each cell's fields are up-to-date
        self._save_cell_state()

        cells_with_content = [
            c for c in self._canvas_grid.all_cells() if c.has_content()
        ]
        if not cells_with_content:
            self.toast.show("No cells have content to save", "warning")
            return

        # Remember which cell is currently active so we can restore it
        original_cell = self._canvas_grid.active_cell
        saved = 0
        skipped = 0

        for cell in cells_with_content:
            # Temporarily swap app-level refs to this cell's state
            self.layer_stack = cell.layer_stack
            self.canvas = cell.canvas
            self._documents = cell.documents
            self._active_doc_index = cell.active_doc_index
            self._downsample_factor = cell.downsample_factor
            self._adjustments = cell.adjustments
            self._session_dir = cell.session_dir
            self._roi_import_path = cell.roi_import_path

            if not cell.layer_stack.roi_layers or cell.layer_stack.image_layer is None:
                skipped += 1
                continue

            # Use the existing save logic (it reads self.layer_stack, etc.)
            self.save_session_progress()
            # Write back session_dir that save_session_progress may have created
            cell.session_dir = self._session_dir
            saved += 1

        # Restore refs to the original active cell
        self.layer_stack = original_cell.layer_stack
        self.canvas = original_cell.canvas
        self._documents = original_cell.documents
        self._active_doc_index = original_cell.active_doc_index
        self._downsample_factor = original_cell.downsample_factor
        self._adjustments = original_cell.adjustments
        self._session_dir = original_cell.session_dir
        self._roi_import_path = original_cell.roi_import_path

        label = f"({self._canvas_grid.rows}x{self._canvas_grid.cols})"
        if saved:
            self.toast.show(
                f"Saving {saved} cell(s) {label}..." +
                (f" ({skipped} skipped)" if skipped else ""),
                "info",
            )
        else:
            self.toast.show(f"No cells had ROIs to save {label}", "warning")

    def restore_from_session(self):
        """Restore ROIs from a previous session folder."""
        if self.layer_stack.image_layer is None:
            self.toast.show("Load an image first", "warning")
            return

        doc = self._documents[self._active_doc_index] if self._documents else None
        image_path = doc.image_path if doc and doc.image_path else None
        if image_path:
            image_dir = os.path.dirname(image_path)
            stem = os.path.splitext(os.path.basename(image_path))[0]
        else:
            image_dir = self._last_dir()
            stem = doc.name if doc else "untitled"

        if not image_dir:
            self.toast.show("No directory to search for sessions", "warning")
            return

        from montaris.io.session import find_sessions
        sessions = find_sessions(image_dir, stem)
        if not sessions:
            self.toast.show("No sessions found", "info")
            return

        # Build selection list
        items = []
        for folder, meta in sessions:
            ts = meta.get('timestamp', '?')
            count = meta.get('roi_count', '?')
            ds = meta.get('downsample_factor', 1)
            items.append(f"{ts}  —  {count} ROIs  (ds={ds}x)")

        item, ok = QInputDialog.getItem(
            self, "Restore from Session",
            f"Found {len(sessions)} session(s). Select one:",
            items, 0, False,
        )
        if not ok:
            return

        idx = items.index(item)
        folder, meta = sessions[idx]

        # Ask replace or keep
        action = self._ask_replace_or_keep()
        if action is None:
            return
        if action == "replace":
            self.canvas._selection.clear()
            self.layer_stack.roi_layers.clear()
            self.layer_stack._color_index = 0
            self.canvas._active_layer = None

        self._session_dir = folder
        self._restore_session_rois(folder, meta)

    def _restore_session_rois(self, folder, meta):
        """Import ROIs from a session folder."""
        from montaris.io.imagej_roi import (
            read_imagej_roi, imagej_roi_to_mask, scale_roi_dict,
            legacy_session_roi_to_mask, looks_like_legacy_session_roi)

        # Sessions saved before 2.3.1 hold outlines through rounded pixel
        # centres: restore those exactly as earlier versions did. Each file
        # is checked, in case a save over an old session stopped part-way.
        legacy_session = meta.get('roi_coordinate_space') != 'pixel_edges'
        roi_names = meta.get('roi_names', [])
        roi_colors = meta.get('roi_colors', [])
        roi_opacities = meta.get('roi_opacities', [])
        roi_files = meta.get('roi_files')  # indexed filenames (v1.1+), or None
        session_ds = meta.get('downsample_factor', 1)

        doc = self._documents[self._active_doc_index] if self._documents else None
        current_ds = doc.downsample_factor if doc else 1
        img = self.layer_stack.image_layer
        img_h, img_w = img.data.shape[:2]

        # Calculate scale factor if ds factors differ
        need_scale = session_ds != current_ds
        if need_scale:
            scale = session_ds / current_ds  # e.g. session=2, current=1 → scale=2 (upscale)
        else:
            scale = 1.0

        progress = QProgressDialog("Restoring ROIs...", "Cancel", 0, len(roi_names), self)
        progress.setWindowTitle("Restore Session")
        progress.setMinimumDuration(0)
        progress.setValue(0)
        QApplication.processEvents()

        insert_at = len(self.layer_stack.roi_layers)
        count = 0

        for i, name in enumerate(roi_names):
            if progress.wasCanceled():
                break

            # Resolve filename: prefer indexed roi_files, fall back to name-based
            if roi_files and i < len(roi_files):
                filename = roi_files[i]
                if filename is None:
                    continue  # was empty mask at save time
            else:
                safe_name = _sanitize_roi_filename(name)
                filename = f"{safe_name}.roi"

            roi_path = os.path.join(folder, filename)
            if not os.path.isfile(roi_path):
                continue

            try:
                roi_data = read_imagej_roi(roi_path)
                if legacy_session and looks_like_legacy_session_roi(roi_data):
                    mask = legacy_session_roi_to_mask(
                        roi_data, img_w, img_h, scale if need_scale else None)
                elif need_scale and session_ds == 1 and current_ds > 1:
                    # a full-size session shown downsampled: fill the
                    # full-size outlines at the pixels the image shows
                    mask = imagej_roi_to_mask(roi_data, img_w, img_h,
                                              sample_stride=current_ds)
                else:
                    if need_scale:
                        roi_data = scale_roi_dict(roi_data, scale, scale,
                                                  sample_origin=scale < 1,
                                                  source_ds=session_ds)
                    mask = imagej_roi_to_mask(roi_data, img_w, img_h)
                if not mask.any():
                    continue

                color = tuple(roi_colors[i]) if i < len(roi_colors) else ROI_COLORS[count % len(ROI_COLORS)]
                opacity = roi_opacities[i] if i < len(roi_opacities) else 128
                roi_name = generate_unique_roi_name(name, self.layer_stack.roi_layers)

                from montaris.core.rle import rle_encode
                rle_bytes, rle_shape = rle_encode(mask)
                del mask
                roi = ROILayer.__new__(ROILayer)
                roi.name = roi_name
                roi._mask = None
                roi._rle_data = rle_bytes
                roi._mask_shape = rle_shape
                roi.color = color
                roi.opacity = opacity
                roi.visible = True
                roi.fill_mode = "solid"
                roi._dirty_rect = None
                roi.offset_x = 0
                roi.offset_y = 0
                roi._cached_bbox = None
                roi._bbox_valid = False
                self.layer_stack.insert_roi(insert_at + count, roi)
                count += 1
            except Exception:
                continue  # skip corrupt .roi files

            progress.setValue(i + 1)
            QApplication.processEvents()

        # Labels volume (3D ROIs) — rehydrate if the session wrote one.
        volume_count = self._restore_session_volume_labels(folder, meta, doc)

        progress.close()
        self.canvas.refresh_overlays()
        self.layer_panel.refresh()

        parts = []
        if count:
            parts.append(f"{count} 2D ROI(s)")
        if volume_count:
            parts.append(f"{volume_count} 3D ROI(s)")
        if not parts:
            parts.append("0 ROIs")
        msg = "Restored " + ", ".join(parts)
        if need_scale:
            msg += f" (scaled from ds={session_ds}x to ds={current_ds}x)"
        self.toast.show(msg, "success")
        QTimer.singleShot(0, lambda: self.layer_stack.compress_inactive(self.canvas._active_layer))

    def _restore_session_volume_labels(self, folder, meta, doc):
        """Hydrate per-doc ``labels_3d`` + ``labels_meta`` from a session.

        Sessions written by this build store a ``volume_labels`` manifest
        listing one entry per labeled doc. Older sessions (or read-only
        back-compat) store a single ``labels_file`` which is rehydrated
        into ``doc``. Returns the total number of 3D ROIs added across all
        docs; silently skips docs whose shape doesn't match.
        """
        manifest = meta.get('volume_labels')
        # Legacy fallback: sessions written before the multi-doc manifest
        # only had ``labels_file`` pointing at a single TIFF, assumed to
        # belong to the active doc.
        if not manifest:
            labels_file = meta.get('labels_file')
            if not labels_file:
                return 0
            manifest = [{
                'doc_name': doc.name if doc is not None else None,
                'file': labels_file,
                'shape': meta.get('labels_shape'),
            }]
        from montaris.io.volume_labels import load_volume_labels
        from montaris.layers import VolumeROILayer

        # Map doc_name → doc for manifest lookups; unnamed/legacy entries
        # fall back to the active doc.
        by_name = {d.name: d for d in (self._documents or [])}
        total = 0
        for entry in manifest:
            fname = entry.get('file')
            if not fname:
                continue
            labels_path = os.path.join(folder, fname)
            if not os.path.isfile(labels_path):
                continue
            target = by_name.get(entry.get('doc_name')) if entry.get('doc_name') else doc
            if target is None or getattr(target, 'volume_data', None) is None:
                continue
            try:
                labels, labels_meta = load_volume_labels(labels_path)
            except Exception:  # noqa: BLE001 — surfaced via toast
                self.toast.show(
                    f"Session labels TIFF could not be read: {fname}",
                    "warning",
                )
                continue
            if labels.shape != target.volume_data.shape:
                self.toast.show(
                    f"Session labels shape {labels.shape} doesn't match "
                    f"document '{target.name}' — 3D ROIs skipped.",
                    "warning",
                )
                continue
            # Drop existing VolumeROILayers for this doc to avoid duplicates.
            self.layer_stack.roi_layers = [
                r for r in self.layer_stack.roi_layers
                if not (getattr(r, 'is_volume', False)
                        and getattr(r, '_doc', None) is target)
            ]
            # Previous-session undo patches would replay into the freshly
            # rehydrated labels array; drop them.
            self.undo_stack.purge_for_doc(target)
            target.labels_3d = labels
            target.labels_meta = dict(labels_meta)
            target.labels_next_id = (max(labels_meta.keys()) + 1) if labels_meta else 1
            for lid in sorted(labels_meta.keys()):
                self.layer_stack.roi_layers.append(VolumeROILayer(target, int(lid)))
            total += len(labels_meta)
        if total and self._view3d_panel is not None:
            self._view3d_panel.refresh_labels()
        return total

    def _on_save_progress_toggled(self, checked):
        self._save_progress_btn.setVisible(checked)
        self._save_progress_shortcut.setEnabled(checked)

    def _auto_save_initial_session(self, target_canvas=None):
        """Auto-save session after ROI import (called once per cell).

        *target_canvas* pins which cell the save is for.  If the user
        switched away, we temporarily swap refs to save that cell's state
        rather than retrying indefinitely.
        """
        if not self._save_progress_act.isChecked():
            return

        # Find the target cell
        target_cell = None
        if hasattr(self, '_canvas_grid'):
            for c in self._canvas_grid.all_cells():
                if target_canvas is not None and c.canvas is target_canvas:
                    target_cell = c
                    break
            if target_cell is None:
                target_cell = self._canvas_grid.active_cell
        if target_cell and getattr(target_cell, '_initial_session_saved', False):
            return

        need_swap = (target_canvas is not None and target_canvas is not self.canvas
                     and target_cell is not None)
        if need_swap:
            # Target cell is not active — save its state first, then
            # temporarily swap refs so save_session_progress works on it.
            self._save_cell_state()
            saved_refs = (self.layer_stack, self.canvas, self._documents,
                          self._active_doc_index, self._downsample_factor,
                          self._adjustments, self._session_dir, self._roi_import_path)
            self.layer_stack = target_cell.layer_stack
            self.canvas = target_cell.canvas
            self._documents = target_cell.documents
            self._active_doc_index = target_cell.active_doc_index
            self._downsample_factor = target_cell.downsample_factor
            self._adjustments = target_cell.adjustments
            self._session_dir = target_cell.session_dir
            self._roi_import_path = target_cell.roi_import_path

        if not self.layer_stack.roi_layers:
            if need_swap:
                (self.layer_stack, self.canvas, self._documents,
                 self._active_doc_index, self._downsample_factor,
                 self._adjustments, self._session_dir, self._roi_import_path) = saved_refs
            return

        if target_cell:
            target_cell._initial_session_saved = True
        self.save_session_progress()

        if need_swap:
            # Write back session_dir that may have been created
            target_cell.session_dir = self._session_dir
            (self.layer_stack, self.canvas, self._documents,
             self._active_doc_index, self._downsample_factor,
             self._adjustments, self._session_dir, self._roi_import_path) = saved_refs

    def _auto_detect_session(self, folder):
        """Prompt user if sessions are found for the current image."""
        if not self._documents:
            return
        # Skip if ROIs were already loaded (e.g. from auto-detect ZIP)
        if self.layer_stack.roi_layers:
            return
        doc = self._documents[self._active_doc_index]
        stem = doc.name

        from montaris.io.session import find_sessions
        sessions = find_sessions(folder, stem)
        if not sessions:
            return

        newest_folder, newest_meta = sessions[0]
        ts = newest_meta.get('timestamp', '?')
        count = newest_meta.get('roi_count', '?')

        reply = QMessageBox.question(
            self, "Session Found",
            f"Found {len(sessions)} session(s) for this image.\n"
            f"Most recent: {ts} ({count} ROIs)\n\nRestore most recent?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self._session_dir = newest_folder
            self._restore_session_rois(newest_folder, newest_meta)

    def export_roi_png(self):
        if not self.layer_stack.roi_layers:
            QMessageBox.information(self, "Info", "No ROIs to export.")
            return
        self._flatten_roi_offsets()
        resolution = self._ask_export_resolution()
        if resolution is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export ROI(s) as PNG", os.path.join(self._last_dir(), "roi_export.png"),
            "PNG (*.png);;All Files (*)",
        )
        if path:
            self._update_last_dir(path)
            self.export_roi_png_to(path, upscale=(resolution == "original"))

    def _upscale_mask_if_needed(self, mask):
        """Upscale mask if image was downsampled (A.14)."""
        if self._downsample_factor <= 1:
            return mask
        f = self._downsample_factor
        # Find original_shape from current document
        original_shape = None
        if 0 <= self._active_doc_index < len(self._documents):
            original_shape = self._documents[self._active_doc_index].original_shape
        upscaled = np.repeat(np.repeat(mask, f, axis=0), f, axis=1)
        if original_shape is not None:
            oh, ow = original_shape[:2]
            upscaled = upscaled[:oh, :ow]
        return upscaled

    def export_roi_png_to(self, path, upscale=True):
        try:
            from PIL import Image
            h, w = self.layer_stack.image_layer.shape[:2]

            rois = self.layer_stack.roi_layers
            n = len(rois)
            progress = QProgressDialog("Exporting PNG masks...", "Cancel", 0, n, self)
            progress.setWindowModality(Qt.WindowModal)
            progress.setMinimumDuration(0)

            base, ext = os.path.splitext(path)
            if not ext:
                ext = '.png'

            def _export_single_png(mask, out_path):
                img = Image.fromarray(mask)
                img.save(out_path)

            with busy_cursor("Exporting PNG masks...", self, log_as="io.export_png"):
                # Build jobs
                jobs = []
                for i, roi in enumerate(rois):
                    mask = self._get_export_mask(roi, upscale)
                    if n == 1:
                        out_path = base + ext
                    else:
                        safe_name = roi.name.replace("/", "_").replace("\\", "_")
                        out_path = f"{base}_{safe_name}{ext}"
                    jobs.append((mask, out_path))

                _last_pe = time.monotonic()
                if n > 3:
                    from montaris.core.workers import get_pool
                    futures = [get_pool().submit(_export_single_png, m, p) for m, p in jobs]
                    for i, fut in enumerate(futures):
                        if progress.wasCanceled():
                            return
                        fut.result()
                        progress.setValue(i + 1)
                        _last_pe = should_process_events(_last_pe)
                else:
                    for i, (mask, out_path) in enumerate(jobs):
                        if progress.wasCanceled():
                            return
                        _export_single_png(mask, out_path)
                        progress.setValue(i + 1)
                        _last_pe = should_process_events(_last_pe)

            progress.close()
            self.toast.show(f"Exported {n} PNG mask(s)", "success")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to export:\n{e}")

    # -- ImageJ ROI (Phase 7) --

    def import_imagej_roi(self):
        if self.layer_stack.image_layer is None:
            QMessageBox.information(self, "Info", "Load an image first.")
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Import ImageJ ROI(s)", self._last_dir(),
            "ImageJ ROI (*.roi);;All Files (*)",
        )
        if not paths:
            return
        self._update_last_dir(paths)
        try:
            from montaris.io.imagej_roi import read_imagej_roi, imagej_roi_to_mask, scale_roi_dict
            from montaris.core.rle import rle_encode
            h, w = self.layer_stack.image_layer.shape[:2]
            ds = self._downsample_factor
            n = len(paths)
            # Insert after currently selected ROI, or append at end
            active = self.canvas._active_layer
            if active and active in self.layer_stack.roi_layers:
                insert_at = self.layer_stack.roi_layers.index(active) + 1
            else:
                insert_at = len(self.layer_stack.roi_layers)
            if n > 1:
                progress = QProgressDialog("Importing ImageJ ROIs…", "Cancel", 0, n + 1, self)
                progress.setWindowModality(Qt.WindowModal)
            else:
                progress = None

            def _decode_and_compress(path, tw, th, do_scale, sx, sy):
                """Read .roi file, rasterize mask, and RLE-compress immediately."""
                roi_dict = read_imagej_roi(path)
                if do_scale:        # downsampled image: the shown pixels of the full-size ROI
                    mask = imagej_roi_to_mask(roi_dict, tw, th, sample_stride=ds)
                    roi_dict = scale_roi_dict(roi_dict, sx, sy, sample_origin=True)
                else:
                    mask = imagej_roi_to_mask(roi_dict, tw, th)
                t, b = roi_dict['top'], roi_dict['bottom']
                l, r = roi_dict['left'], roi_dict['right']
                t = max(0, t); l = max(0, l)
                b = min(th, b + 1); r = min(tw, r + 1)
                bbox = (t, b, l, r) if b > t and r > l else None
                rle_bytes, rle_shape = rle_encode(mask)
                return rle_bytes, rle_shape, bbox

            def _init_roi(name, rle_bytes, rle_shape, bbox):
                """Create ROILayer pre-compressed to minimize peak memory."""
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
                if bbox is not None:
                    roi._cached_bbox = bbox
                    roi._bbox_valid = True
                else:
                    roi._cached_bbox = None
                    roi._bbox_valid = False
                return roi

            need_scale = ds > 1
            sx = 1.0 / ds if need_scale else 1.0
            sy = 1.0 / ds if need_scale else 1.0
            count = 0

            with busy_cursor("Importing ImageJ ROIs...", self, log_as="io.import_imagej"):
                if n > 3:
                    from montaris.core.workers import get_pool, worker_count
                    pool = get_pool()
                    batch_sz = worker_count()
                    for batch_start in range(0, n, batch_sz):
                        batch = paths[batch_start:batch_start + batch_sz]
                        futures = [
                            (os.path.splitext(os.path.basename(p))[0],
                             pool.submit(_decode_and_compress, p, w, h, need_scale, sx, sy))
                            for p in batch
                        ]
                        for i, (name, fut) in enumerate(futures):
                            if progress and progress.wasCanceled():
                                break
                            rle_bytes, rle_shape, bbox = fut.result()
                            roi = _init_roi(name, rle_bytes, rle_shape, bbox)
                            self.layer_stack.insert_roi(insert_at + count, roi)
                            count += 1
                            if progress:
                                progress.setValue(batch_start + i + 1)
                                QApplication.processEvents()
                else:
                    for i, path in enumerate(paths):
                        if progress and progress.wasCanceled():
                            break
                        rle_bytes, rle_shape, bbox = _decode_and_compress(
                            path, w, h, need_scale, sx, sy)
                        roi = _init_roi(
                            os.path.splitext(os.path.basename(path))[0],
                            rle_bytes, rle_shape, bbox)
                        self.layer_stack.insert_roi(insert_at + count, roi)
                        count += 1
                        if progress:
                            progress.setValue(i + 1)
                if progress:
                    progress.setLabelText("Rendering ROIs…")
                    progress.setValue(n)
                self.canvas.refresh_overlays()
                self.layer_panel.refresh()
            if progress:
                progress.close()
            self.toast.show(f"Imported {count} ImageJ ROI(s)", "success")
            QTimer.singleShot(0, lambda: self.layer_stack.compress_inactive(self.canvas._active_layer))
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to import:\n{e}")

    def export_active_imagej_roi(self):
        roi = self.canvas._active_layer
        if not roi or not getattr(roi, 'is_roi', False):
            QMessageBox.information(self, "Info", "No active ROI selected.")
            return
        self._flatten_roi_offsets()
        resolution = self._ask_export_resolution()
        if resolution is None:
            return
        upscale = resolution == "original"
        safe_name = roi.name.replace("/", "_").replace("\\", "_")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Active ROI as .roi", os.path.join(self._last_dir(), f"{safe_name}.roi"),
            "ImageJ ROI (*.roi);;All Files (*)",
        )
        if not path:
            return
        self._update_last_dir(path)
        try:
            from montaris.io.imagej_roi import mask_to_imagej_roi, write_imagej_roi
            with busy_cursor("Exporting ImageJ ROI...", self, log_as="io.export_imagej_single"):
                mask = self._get_export_mask(roi, upscale)
                bbox = self._get_export_bbox(roi, upscale)
                roi_dict = mask_to_imagej_roi(mask, roi.name, bbox=bbox)
                if roi_dict:
                    write_imagej_roi(roi_dict, path)
            if roi_dict:
                self.toast.show(f"Exported {roi.name} as .roi", "success")
            else:
                QMessageBox.warning(self, "Warning", "ROI mask is empty, nothing to export.")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to export:\n{e}")

    def export_imagej_rois(self):
        if not self.layer_stack.roi_layers:
            QMessageBox.information(self, "Info", "No ROIs to export.")
            return
        self._flatten_roi_offsets()
        resolution = self._ask_export_resolution()
        if resolution is None:
            return
        upscale = resolution == "original"
        dir_path = QFileDialog.getExistingDirectory(self, "Export ImageJ ROIs to Directory")
        if not dir_path:
            return
        self._update_last_dir(dir_path + "/")
        try:
            from montaris.io.imagej_roi import mask_to_imagej_roi, write_imagej_roi
            n = len(self.layer_stack.roi_layers)
            progress = QProgressDialog("Exporting ImageJ ROIs...", "Cancel", 0, n, self)
            progress.setWindowModality(Qt.WindowModal)
            progress.setMinimumDuration(0)

            def _export_single_imagej(mask, name, dp, bbox=None):
                roi_dict = mask_to_imagej_roi(mask, name, bbox=bbox)
                if roi_dict:
                    safe_name = name.replace("/", "_").replace("\\", "_")
                    write_imagej_roi(roi_dict, os.path.join(dp, f"{safe_name}.roi"))
                    return True
                return False

            with busy_cursor("Exporting ImageJ ROIs...", self, log_as="io.export_imagej_bulk"):
                _last_pe = time.monotonic()
                if upscale:
                    # Serial path: upscaled masks are large, process one at a time
                    count = 0
                    for i, roi in enumerate(self.layer_stack.roi_layers):
                        if progress.wasCanceled():
                            break
                        mask = self._get_export_mask(roi, True)
                        bbox = self._get_export_bbox(roi, True)
                        if _export_single_imagej(mask, roi.name, dir_path, bbox):
                            count += 1
                        del mask
                        progress.setValue(i + 1)
                        _last_pe = should_process_events(_last_pe)
                elif n > 3:
                    from montaris.core.workers import get_pool
                    futures = []
                    for roi in self.layer_stack.roi_layers:
                        fut = get_pool().submit(_export_single_imagej, roi.mask, roi.name, dir_path, roi.get_bbox())
                        futures.append(fut)
                    count = 0
                    for i, fut in enumerate(futures):
                        if progress.wasCanceled():
                            break
                        if fut.result():
                            count += 1
                        progress.setValue(i + 1)
                        _last_pe = should_process_events(_last_pe)
                else:
                    count = 0
                    for i, roi in enumerate(self.layer_stack.roi_layers):
                        if progress.wasCanceled():
                            break
                        if _export_single_imagej(roi.mask, roi.name, dir_path, roi.get_bbox()):
                            count += 1
                        progress.setValue(i + 1)
                        _last_pe = should_process_events(_last_pe)
            progress.close()
            self.toast.show(f"Exported {count} ImageJ ROI(s)", "success")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to export:\n{e}")

    def batch_export_rois(self):
        if not self.layer_stack.roi_layers:
            QMessageBox.information(self, "Info", "No ROIs to export.")
            return
        self._flatten_roi_offsets()
        resolution = self._ask_export_resolution()
        if resolution is None:
            return
        upscale = resolution == "original"
        path, filt = QFileDialog.getSaveFileName(
            self, "Batch Export ROIs", os.path.join(self._last_dir(), "rois"),
            "NumPy Archive (*.npz);;ImageJ ROI Directory;;PNG (*.png)",
        )
        if not path:
            return
        self._update_last_dir(path)
        try:
            with busy_cursor("Batch exporting...", self, log_as="io.batch_export"):
                n = len(self.layer_stack.roi_layers)
                if filt.startswith("NumPy"):
                    progress = QProgressDialog("Saving ROIs (compressing)...", None, 0, n, self)
                    progress.setWindowModality(Qt.WindowModal)
                    progress.setMinimumDuration(0)
                    _last_pe = [time.monotonic()]

                    def _on_progress(i):
                        progress.setValue(i)
                        _last_pe[0] = should_process_events(_last_pe[0])

                    mt = self._upscale_mask_if_needed if upscale else None
                    save_roi_set(path, self.layer_stack.roi_layers, progress_callback=_on_progress, mask_transform=mt)
                    progress.close()
                elif filt.startswith("ImageJ"):
                    from montaris.io.imagej_roi import mask_to_imagej_roi, write_imagej_roi
                    os.makedirs(path, exist_ok=True)
                    progress = QProgressDialog("Exporting ImageJ ROIs...", "Cancel", 0, n, self)
                    progress.setWindowModality(Qt.WindowModal)
                    progress.setMinimumDuration(0)
                    cancelled = False
                    _last_pe = time.monotonic()
                    for i, roi in enumerate(self.layer_stack.roi_layers):
                        if progress.wasCanceled():
                            cancelled = True
                            break
                        mask = self._get_export_mask(roi, upscale)
                        bbox = self._get_export_bbox(roi, upscale)
                        roi_dict = mask_to_imagej_roi(mask, roi.name, bbox=bbox)
                        if roi_dict:
                            safe_name = roi.name.replace("/", "_").replace("\\", "_")
                            write_imagej_roi(roi_dict, os.path.join(path, f"{safe_name}.roi"))
                        del mask
                        progress.setValue(i + 1)
                        _last_pe = should_process_events(_last_pe)
                    progress.close()
                    if cancelled:
                        self.toast.show("Export cancelled", "warning")
                        return
                elif filt.startswith("PNG"):
                    self.export_roi_png_to(path, upscale=upscale)
            self.toast.show(f"Batch exported to {os.path.basename(path)}", "success")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to batch export:\n{e}")

    def _auto_load_instructions(self, folder):
        """Auto-load .txt files containing 'instructions' in their name from folder."""
        try:
            matches = sorted(
                f for f in os.listdir(folder)
                if f.lower().endswith('.txt') and 'instruction' in f.lower()
            )
            if not matches:
                return
            parts = []
            for fname in matches:
                with open(os.path.join(folder, fname), 'r') as f:
                    parts.append(f"=== {fname} ===\n{f.read()}")
            self._last_instructions_text = "\n\n".join(parts) if len(parts) > 1 else parts[0].split("\n", 1)[1]
            names = ", ".join(matches)
            self.toast.show(f"Auto-loaded instructions: {names}", "success")
        except OSError:
            pass

    def _auto_detect_roi_zip(self, folder):
        """Prompt user if exactly one ROI .zip file is found in folder or subfolders."""
        try:
            zips = []
            for root, dirs, files in os.walk(folder):
                for f in files:
                    if f.lower().endswith('.zip'):
                        zips.append(os.path.join(root, f))
            if len(zips) != 1:
                return
            zip_path = zips[0]
            display = os.path.relpath(zip_path, folder)
            reply = QMessageBox.question(
                self, "ROI ZIP detected",
                f"ROI ZIP detected:\n{display}\n\nImport?\n\n"
                f"Note: Auto-import only works when there is exactly one ZIP in the folder tree.",
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply == QMessageBox.Yes:
                self.import_roi_zip(zip_path)
        except OSError:
            pass

    def load_instructions_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Instructions", self._last_dir(),
            "Text (*.txt);;All Files (*)",
        )
        if not path:
            return
        self._update_last_dir(path)
        try:
            with open(path, 'r') as f:
                self._last_instructions_text = f.read()
            self.toast.show(f"Loaded instructions: {os.path.basename(path)}", "success")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load instructions:\n{e}")

    # -- Replace / Keep dialog for imports --

    def _ask_replace_or_keep(self):
        """Ask whether to replace existing ROIs or keep and add. Returns 'replace', 'keep', or None."""
        if not self.layer_stack.roi_layers:
            return "keep"
        from montaris.widgets.alert_modal import AlertModal
        result = AlertModal.confirm(
            self, "Existing ROIs",
            "There are existing ROIs. What would you like to do?",
            ["Replace All", "Keep & Add New", "Cancel"],
        )
        if result == "Replace All":
            return "replace"
        elif result == "Keep & Add New":
            return "keep"
        return None

    def _ask_export_resolution(self):
        """Ask whether to export at original or current resolution.

        Returns 'original', 'current', or None (cancelled).
        Skips dialog silently when ds_factor == 1.
        """
        ds = self._downsample_factor
        if ds <= 1:
            return "current"
        h, w = self.layer_stack.image_layer.shape[:2]
        orig_w, orig_h = w * ds, h * ds
        original_shape = None
        if 0 <= self._active_doc_index < len(self._documents):
            original_shape = self._documents[self._active_doc_index].original_shape
        if original_shape:
            orig_h, orig_w = original_shape[:2]
        from montaris.widgets.alert_modal import AlertModal
        result = AlertModal.confirm(
            self, "Export Resolution",
            f"Image was downsampled {ds}x. Export at which resolution?",
            [f"Original ({orig_w}\u00d7{orig_h})", f"Current ({w}\u00d7{h})", "Cancel"],
        )
        if result and result.startswith("Original"):
            return "original"
        elif result and result.startswith("Current"):
            return "current"
        return None

    def _get_export_mask(self, roi, upscale):
        """Get mask, optionally upscaled to original resolution."""
        if not upscale or self._downsample_factor <= 1:
            return roi.mask
        return self._upscale_mask_if_needed(roi.mask)

    def _get_export_bbox(self, roi, upscale):
        """Get bbox, optionally scaled to original resolution."""
        bbox = roi.get_bbox()
        if not upscale or self._downsample_factor <= 1 or bbox is None:
            return bbox
        f = self._downsample_factor
        t, b, l, r = bbox
        scaled = (t * f, b * f, l * f, r * f)
        original_shape = None
        if 0 <= self._active_doc_index < len(self._documents):
            original_shape = self._documents[self._active_doc_index].original_shape
        if original_shape:
            oh, ow = original_shape[:2]
            scaled = (scaled[0], min(scaled[1], oh), scaled[2], min(scaled[3], ow))
        return scaled

    # -- Import PNG masks --

    def import_png_masks(self):
        if self.layer_stack.image_layer is None:
            QMessageBox.information(self, "Info", "Load an image first.")
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Import PNG Masks", self._last_dir(),
            "PNG Masks (*.png);;All Files (*)",
        )
        if not paths:
            return
        self._update_last_dir(paths)
        action = self._ask_replace_or_keep()
        if action is None:
            return
        if action == "replace":
            self.layer_stack.roi_layers.clear()
            self.layer_stack._color_index = 0
            self.canvas._selection.clear()
        try:
            from PIL import Image
            h, w = self.layer_stack.image_layer.shape[:2]
            n = len(paths)
            # Insert after currently selected ROI, or append at end
            active = self.canvas._active_layer
            if active and active in self.layer_stack.roi_layers:
                insert_at = self.layer_stack.roi_layers.index(active) + 1
            else:
                insert_at = len(self.layer_stack.roi_layers)
            if n > 1:
                progress = QProgressDialog("Importing PNG masks...", "Cancel", 0, n, self)
                progress.setWindowModality(Qt.WindowModal)
            else:
                progress = None

            def _decode_png_compressed(p, tw, th):
                from montaris.core.rle import rle_encode
                img = Image.open(p).convert('L')
                arr = np.array(img)
                if arr.shape != (th, tw):
                    arr = np.array(img.resize((tw, th), Image.NEAREST))
                mask = (arr > 0).astype(np.uint8) * 255
                rle_bytes, rle_shape = rle_encode(mask)
                return rle_bytes, rle_shape

            def _init_roi(name, rle_bytes, rle_shape):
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
                return roi

            count = 0
            with busy_cursor("Importing PNG masks...", self, log_as="io.import_png"):
                if n > 3:
                    from montaris.core.workers import get_pool, worker_count
                    pool = get_pool()
                    batch_sz = worker_count()
                    for batch_start in range(0, n, batch_sz):
                        batch = paths[batch_start:batch_start + batch_sz]
                        futures = [
                            (os.path.splitext(os.path.basename(p))[0],
                             pool.submit(_decode_png_compressed, p, w, h))
                            for p in batch
                        ]
                        for i, (name, fut) in enumerate(futures):
                            if progress and progress.wasCanceled():
                                break
                            rle_bytes, rle_shape = fut.result()
                            roi = _init_roi(name, rle_bytes, rle_shape)
                            self.layer_stack.insert_roi(insert_at + count, roi)
                            count += 1
                            if progress:
                                progress.setValue(batch_start + i + 1)
                                QApplication.processEvents()
                else:
                    for i, path in enumerate(paths):
                        if progress and progress.wasCanceled():
                            break
                        rle_bytes, rle_shape = _decode_png_compressed(path, w, h)
                        name = os.path.splitext(os.path.basename(path))[0]
                        roi = _init_roi(name, rle_bytes, rle_shape)
                        self.layer_stack.insert_roi(insert_at + count, roi)
                        count += 1
                        if progress:
                            progress.setValue(i + 1)

            if progress:
                progress.close()
            self.canvas.refresh_overlays()
            self.layer_panel.refresh()
            self.toast.show(f"Imported {len(paths)} PNG mask(s)", "success")
            QTimer.singleShot(0, lambda: self.layer_stack.compress_inactive(self.canvas._active_layer))
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to import PNG masks:\n{e}")

    # -- Import ROI ZIP --

    def import_roi_zip(self, path=None):
        if self.layer_stack.image_layer is None:
            QMessageBox.information(self, "Info", "Load an image first.")
            return
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "Load ROI ZIP", self._last_dir(),
                "ZIP Archive (*.zip);;All Files (*)",
            )
            if not path:
                return
            self._update_last_dir(path)
        self._roi_import_path = path  # remember source for Student Session export
        action = self._ask_replace_or_keep()
        if action is None:
            return
        if action == "replace":
            self.layer_stack.roi_layers.clear()
            self.layer_stack._color_index = 0
            self.canvas._selection.clear()
        _t0 = time.perf_counter()
        try:
            import zipfile
            from montaris.io.imagej_roi import read_imagej_roi, imagej_roi_to_mask
            from PIL import Image
            import io as _io
            img_h, img_w = self.layer_stack.image_layer.shape[:2]

            # First pass: scan .roi files to find max extent
            max_w, max_h = img_w, img_h
            roi_entries = []
            with zipfile.ZipFile(path, 'r') as zf:
                names = zf.namelist()
                for idx, name in enumerate(names):
                    lower = name.lower()
                    data = zf.read(name)
                    base = os.path.splitext(os.path.basename(name))[0]
                    if lower.endswith('.roi'):
                        roi_dict = read_imagej_roi(data)
                        max_w = max(max_w, roi_dict['right'])
                        max_h = max(max_h, roi_dict['bottom'])
                        # Outline coordinates are pixel corners: an ROI that
                        # reaches the right edge has x == image width.
                        if roi_dict.get('x_coords') is not None:
                            max_w = max(max_w, int(np.ceil(roi_dict['x_coords'].max())))
                            max_h = max(max_h, int(np.ceil(roi_dict['y_coords'].max())))
                        if roi_dict.get('paths'):
                            for sub_path in roi_dict['paths']:
                                for x, y in sub_path:
                                    max_w = max(max_w, int(np.ceil(x)))
                                    max_h = max(max_h, int(np.ceil(y)))
                        roi_entries.append(('roi', base, roi_dict))
                    elif lower.endswith('.png'):
                        roi_entries.append(('png', base, data))

            # Scale ROI coordinates to fit image if needed
            w, h = img_w, img_h
            ds = self._downsample_factor
            if ds > 1:
                need_scale = True
                scale_x = 1.0 / ds
                scale_y = 1.0 / ds
            else:
                need_scale = max_w > img_w or max_h > img_h
                if need_scale:
                    scale_x = img_w / max(max_w, 1)
                    scale_y = img_h / max(max_h, 1)

            # Insert after currently selected ROI, or append at end
            active = self.canvas._active_layer
            if active and active in self.layer_stack.roi_layers:
                insert_at = self.layer_stack.roi_layers.index(active) + 1
            else:
                insert_at = len(self.layer_stack.roi_layers)

            QApplication.setOverrideCursor(Qt.WaitCursor)
            count = 0
            total = len(roi_entries)
            progress = QProgressDialog(f"Importing {total} ROI(s)...", "Cancel", 0, total, self)
            progress.setWindowModality(Qt.WindowModal)
            progress.setMinimumDuration(0)
            progress.show()
            QApplication.processEvents()

            def _decode_roi_entry(entry_type, payload, tw, th, sx, sy, do_scale):
                from montaris.core.rle import rle_encode
                if entry_type == 'roi':
                    roi_dict = payload
                    from montaris.io.imagej_roi import scale_roi_dict
                    if do_scale and ds > 1:     # the shown pixels of the full-size ROI
                        mask = imagej_roi_to_mask(roi_dict, tw, th, sample_stride=ds)
                        roi_dict = scale_roi_dict(roi_dict, sx, sy, sample_origin=True)
                    else:                       # as is, or fitted from the corner
                        if do_scale:
                            roi_dict = scale_roi_dict(roi_dict, sx, sy)
                        mask = imagej_roi_to_mask(roi_dict, tw, th)
                    # Pre-compute bbox from roi_dict to avoid full-mask scan.
                    # Pad bottom/right by +1 because rasterization uses +2
                    # beyond coordinate max, so mask content can extend 1px
                    # past the ImageJ header bbox.
                    t, b = roi_dict['top'], roi_dict['bottom']
                    l, r = roi_dict['left'], roi_dict['right']
                    t = max(0, t); l = max(0, l)
                    b = min(th, b + 1); r = min(tw, r + 1)
                    bbox = (t, b, l, r) if b > t and r > l else None
                    # RLE-compress immediately to avoid holding full mask in memory
                    rle_bytes, rle_shape = rle_encode(mask)
                    return rle_bytes, rle_shape, bbox
                else:  # png
                    img = Image.open(_io.BytesIO(payload)).convert('L')
                    arr = np.array(img)
                    if arr.shape != (th, tw):
                        arr = np.array(img.resize((tw, th), Image.NEAREST))
                    mask = (arr > 0).astype(np.uint8) * 255
                    rle_bytes, rle_shape = rle_encode(mask)
                    return rle_bytes, rle_shape, None

            sx = scale_x if need_scale else 1.0
            sy = scale_y if need_scale else 1.0

            def _init_roi(name, rle_bytes, rle_shape, bbox):
                """Create ROILayer pre-compressed to minimize peak memory."""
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
                # Pre-cache bbox to avoid full-mask scan
                if bbox is not None:
                    roi._cached_bbox = bbox
                    roi._bbox_valid = True
                else:
                    roi._cached_bbox = None
                    roi._bbox_valid = False
                return roi

            if total > 3:
                from montaris.core.workers import get_pool, worker_count
                pool = get_pool()
                batch_sz = worker_count()
                for batch_start in range(0, total, batch_sz):
                    batch = roi_entries[batch_start:batch_start + batch_sz]
                    futures = [
                        (base, pool.submit(_decode_roi_entry, et, pl, w, h, sx, sy, need_scale))
                        for et, base, pl in batch
                    ]
                    for i, (base, fut) in enumerate(futures):
                        if progress.wasCanceled():
                            break
                        rle_bytes, rle_shape, bbox = fut.result()
                        roi = _init_roi(base, rle_bytes, rle_shape, bbox)
                        self.layer_stack.insert_roi(insert_at + count, roi)
                        count += 1
                        progress.setValue(batch_start + i + 1)
                        QApplication.processEvents()
            else:
                for i, (entry_type, base, payload) in enumerate(roi_entries):
                    if progress.wasCanceled():
                        break
                    rle_bytes, rle_shape, bbox = _decode_roi_entry(entry_type, payload, w, h, sx, sy, need_scale)
                    roi = _init_roi(base, rle_bytes, rle_shape, bbox)
                    self.layer_stack.insert_roi(insert_at + count, roi)
                    count += 1
                    progress.setValue(i + 1)
                    QApplication.processEvents()

            progress.setLabelText("Rendering ROIs…")
            progress.setRange(0, 0)  # indeterminate
            QApplication.processEvents()
            self.canvas.refresh_overlays()
            self.layer_panel.refresh()
            progress.close()
            QApplication.restoreOverrideCursor()
            msg = f"Loaded {count} ROI(s) from ZIP"
            if need_scale:
                msg += f" (scaled from {max_w}\u00d7{max_h} to {img_w}\u00d7{img_h})"
            self.toast.show(msg, "success")
            from montaris.core.event_logger import EventLogger
            EventLogger.instance().log("io", "import_roi_zip",
                duration_ms=(time.perf_counter() - _t0) * 1000, count=count)
            QTimer.singleShot(0, lambda: self.layer_stack.compress_inactive(self.canvas._active_layer))
            _target = self.canvas
            QTimer.singleShot(500, lambda: self._auto_save_initial_session(_target))
        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Error", f"Failed to import ZIP:\n{e}")

    # -- Export all ROIs as ZIP --

    def export_all_rois_zip(self):
        if not self.layer_stack.roi_layers:
            QMessageBox.information(self, "Info", "No ROIs to export.")
            return
        self._flatten_roi_offsets()
        resolution = self._ask_export_resolution()
        if resolution is None:
            return
        upscale = resolution == "original"
        # Student Session: auto-save to import directory with adj_ prefix
        if self._student_session and self._roi_import_path:
            import_dir = os.path.dirname(self._roi_import_path)
            import_name = os.path.basename(self._roi_import_path)
            path = os.path.join(import_dir, f"adj_{import_name}")
        else:
            path, _ = QFileDialog.getSaveFileName(
                self, "Export All ROIs as ZIP", os.path.join(self._last_dir(), "rois.zip"),
                "ZIP Archive (*.zip);;All Files (*)",
            )
            if not path:
                return
        self._update_last_dir(path)
        try:
            import zipfile
            from montaris.io.imagej_roi import mask_to_imagej_roi, write_imagej_roi_bytes
            n = len(self.layer_stack.roi_layers)
            progress = QProgressDialog("Exporting ROIs to ZIP...", "Cancel", 0, n, self)
            progress.setWindowModality(Qt.WindowModal)
            progress.setMinimumDuration(0)

            def _compute_roi_bytes(mask, name, bbox=None):
                roi_dict = mask_to_imagej_roi(mask, name, bbox=bbox)
                if roi_dict:
                    safe = name.replace("/", "_").replace("\\", "_")
                    return (f"{safe}.roi", write_imagej_roi_bytes(roi_dict))
                return None

            # Compute in parallel, write to zipfile sequentially (not thread-safe)
            with busy_cursor("Exporting ROIs to ZIP...", self, log_as="io.export_zip"):
                _last_pe = time.monotonic()
                if upscale:
                    # Serial: upscaled masks are large, compute+write one at a time
                    results = []
                    cancelled = False
                    for i, roi in enumerate(self.layer_stack.roi_layers):
                        if progress.wasCanceled():
                            cancelled = True
                            break
                        mask = self._get_export_mask(roi, True)
                        bbox = self._get_export_bbox(roi, True)
                        results.append(_compute_roi_bytes(mask, roi.name, bbox))
                        del mask
                        progress.setValue(i + 1)
                        _last_pe = should_process_events(_last_pe)
                elif n > 3:
                    from montaris.core.workers import get_pool
                    futures = [
                        get_pool().submit(_compute_roi_bytes, roi.mask, roi.name, roi.get_bbox())
                        for roi in self.layer_stack.roi_layers
                    ]
                    results = []
                    cancelled = False
                    for i, fut in enumerate(futures):
                        if progress.wasCanceled():
                            cancelled = True
                            break
                        results.append(fut.result())
                        progress.setValue(i + 1)
                        _last_pe = should_process_events(_last_pe)
                else:
                    results = []
                    cancelled = False
                    for i, roi in enumerate(self.layer_stack.roi_layers):
                        if progress.wasCanceled():
                            cancelled = True
                            break
                        results.append(_compute_roi_bytes(roi.mask, roi.name, roi.get_bbox()))
                        progress.setValue(i + 1)
                        _last_pe = should_process_events(_last_pe)

            if not cancelled:
                progress.setLabelText("Writing ZIP file...")
                progress.setValue(0)
                progress.setMaximum(len(results))
                _last_pe = time.monotonic()
                with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as zf:
                    for j, entry in enumerate(results):
                        if entry is not None:
                            zf.writestr(entry[0], entry[1])
                        progress.setValue(j + 1)
                        _last_pe = should_process_events(_last_pe)

            progress.close()
            if cancelled:
                if os.path.exists(path):
                    os.remove(path)
                self.toast.show("Export cancelled", "warning")
            else:
                self.toast.show(f"Exported {n} ROI(s) to ZIP", "success")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to export ZIP:\n{e}")

    def export_all_grid_zips(self):
        """Export every grid cell's ROIs as a separate ZIP file.

        Prompts once for a directory, then writes one ZIP per cell named
        ``cell_R{row}C{col}_{stem}.zip`` (or just ``{stem}.zip`` in 1x1 mode).
        Each cell's own downsample factor is respected for upscaling.
        """
        if not hasattr(self, '_canvas_grid'):
            self.export_all_rois_zip()
            return

        self._save_cell_state()
        cells_with_content = [
            c for c in self._canvas_grid.all_cells()
            if c.has_content() and c.layer_stack.roi_layers
               and c.layer_stack.image_layer is not None
        ]
        if not cells_with_content:
            QMessageBox.information(self, "Info", "No cells with ROIs to export.")
            return

        dir_path = QFileDialog.getExistingDirectory(
            self, "Export All Grid Cells — Choose Directory")
        if not dir_path:
            return
        self._update_last_dir(dir_path + "/")

        original_cell = self._canvas_grid.active_cell
        exported = 0
        errors = []

        for cell in cells_with_content:
            # Swap refs to this cell
            self.layer_stack = cell.layer_stack
            self.canvas = cell.canvas
            self._documents = cell.documents
            self._active_doc_index = cell.active_doc_index
            self._downsample_factor = cell.downsample_factor
            self._adjustments = cell.adjustments
            self._session_dir = cell.session_dir
            self._roi_import_path = cell.roi_import_path

            # Determine stem from source image filenames.
            # Single TIF or multi-channel from one file → use that filename.
            # Multiple separate TIFs → join unique stems with "+".
            stem = "untitled"
            if cell.documents:
                seen = []
                for d in cell.documents:
                    if d.image_path:
                        s = os.path.splitext(os.path.basename(d.image_path))[0]
                        if s not in seen:
                            seen.append(s)
                if seen:
                    stem = "+".join(seen)
                else:
                    stem = cell.documents[0].name

            if not self._canvas_grid.is_single():
                # Use image name as primary identifier; append cell position
                # only to disambiguate when multiple cells share the same stem
                zip_name = f"{stem}_R{cell.row+1}C{cell.col+1}.zip"
            else:
                zip_name = f"{stem}.zip"

            zip_path = os.path.join(dir_path, zip_name)

            try:
                import zipfile
                from montaris.io.imagej_roi import mask_to_imagej_roi, write_imagej_roi_bytes

                self._flatten_roi_offsets()

                # Ask upscale per-cell only if downsampled; default to original
                upscale = self._downsample_factor > 1
                results = []
                for roi in cell.layer_stack.roi_layers:
                    mask = self._get_export_mask(roi, upscale)
                    bbox = self._get_export_bbox(roi, upscale)
                    roi_dict = mask_to_imagej_roi(mask, roi.name, bbox=bbox)
                    if roi_dict:
                        safe = roi.name.replace("/", "_").replace("\\", "_")
                        results.append((f"{safe}.roi", write_imagej_roi_bytes(roi_dict)))
                    if upscale:
                        del mask

                with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
                    for entry_name, entry_bytes in results:
                        zf.writestr(entry_name, entry_bytes)
                exported += 1
            except Exception as e:
                errors.append(f"Cell ({cell.row+1},{cell.col+1}): {e}")

        # Restore refs
        self.layer_stack = original_cell.layer_stack
        self.canvas = original_cell.canvas
        self._documents = original_cell.documents
        self._active_doc_index = original_cell.active_doc_index
        self._downsample_factor = original_cell.downsample_factor
        self._adjustments = original_cell.adjustments
        self._session_dir = original_cell.session_dir
        self._roi_import_path = original_cell.roi_import_path

        if errors:
            QMessageBox.warning(
                self, "Export Errors",
                f"Exported {exported} cell(s) but {len(errors)} failed:\n"
                + "\n".join(errors))
        else:
            self.toast.show(f"Exported {exported} cell(s) as ZIP to {os.path.basename(dir_path)}", "success")

    # -- Auto-fit OOB ROIs --

    # -- Multi-document support (A.10-A.14) --

    def _save_current_document(self):
        """Save current app state into the active MontageDocument."""
        if self._active_doc_index < 0 or self._active_doc_index >= len(self._documents):
            return
        doc = self._documents[self._active_doc_index]
        doc.image_layer = self.layer_stack.image_layer
        # Every field, including the contrast pivot and the Smart Auto /
        # Quick Boost window: the composite draws inactive channels from
        # this, and switching back must restore exactly what was set.
        doc.adjustments = dataclasses.asdict(self._adjustments)
        doc.downsample_factor = self._downsample_factor

    def _switch_to_document(self, index):
        """Switch to a different MontageDocument (shared ROIs, swap image only)."""
        if index < 0 or index >= len(self._documents):
            return
        if index == self._active_doc_index:
            return
        # Save current
        self._save_current_document()
        # Load new — only swap image, ROIs stay shared
        doc = self._documents[index]
        self._active_doc_index = index
        self._downsample_factor = doc.downsample_factor
        self.layer_stack.image_layer = doc.image_layer
        self.layer_panel.update_image_row()
        # Restore adjustments before refresh so the image renders correctly
        self._set_live_adjustments(ImageAdjustments(**doc.adjustments))
        self.canvas.set_tint_color(doc.tint_color)
        if doc.image_layer:
            # Measure this channel's contrast pivot on the plane it shows now
            # (the Z slider may have moved it since the pivot was saved),
            # before drawing it in either view.
            self.adjustments_panel.set_image_data(self._adjustment_source(doc.image_layer))
        if self._composite_mode:
            # Keep showing the merged channels; the switch only changes
            # which channel the Tint button and the adjustment sliders act on.
            self.canvas._display_cache = None  # colour data: previous doc's copy
            self._refresh_composite()
        else:
            self.canvas.refresh_image()
            self._drop_inactive_display_caches()
        self.canvas.refresh_overlays()
        self.undo_stack.clear()
        if doc.image_layer and not self._composite_mode:
            self.minimap.set_image(doc.image_layer.data)
        self._update_tint_btn()
        self._update_z_slider_visibility()
        self.toast.show(f"Switched to: {doc.name}", "info")

    def _get_active_tint(self):
        """Return tint_color of the active document, or None."""
        if 0 <= self._active_doc_index < len(self._documents):
            return self._documents[self._active_doc_index].tint_color
        return None

    def _pick_tint_color(self):
        if self._active_doc_index < 0 or self._active_doc_index >= len(self._documents):
            return
        doc = self._documents[self._active_doc_index]
        initial = QColor(*(doc.tint_color or (255, 255, 255)))
        color = QColorDialog.getColor(
            initial, self, "Channel Tint Color",
            options=QColorDialog.DontUseNativeDialog,
        )
        if color.isValid():
            doc.tint_color = (color.red(), color.green(), color.blue())
            self._update_tint_btn()
            if self._composite_mode:
                self._refresh_composite()
            else:
                self.canvas.set_tint_color(doc.tint_color)
                self.canvas.refresh_image()

    def _clear_tint_color(self):
        if self._active_doc_index < 0 or self._active_doc_index >= len(self._documents):
            return
        doc = self._documents[self._active_doc_index]
        doc.tint_color = None
        self._update_tint_btn()
        if self._composite_mode:
            self._refresh_composite()
        else:
            self.canvas.set_tint_color(None)
            self.canvas.refresh_image()

    def _update_tint_btn(self):
        tint = self._get_active_tint()
        if tint:
            r, g, b = tint
            text_color = "white" if (r * 0.299 + g * 0.587 + b * 0.114) < 128 else "black"
            self._tint_btn.setStyleSheet(
                f"background-color: rgb({r},{g},{b}); color: {text_color};"
            )
        else:
            self._tint_btn.setStyleSheet(_theme.toolbar_btn_style())

    def _auto_fit_rois(self):
        if self.layer_stack.image_layer is None:
            return
        from montaris.core.roi_ops import auto_fit_rois
        h, w = self.layer_stack.image_layer.shape[:2]
        count = auto_fit_rois(self.layer_stack.roi_layers, w, h)
        if count > 0:
            self.canvas.refresh_overlays()
            self.toast.show(f"Auto-fitted {count} ROI(s)", "success")

    # -- View instructions --

    def _show_help(self):
        from montaris.widgets.help_modal import HelpModal
        dlg = HelpModal(self)
        dlg.exec()

    def _show_about(self):
        from montaris import __version__
        dlg = QDialog(self)
        dlg.setWindowTitle("About Montaris-X")
        dlg.setFixedWidth(480)
        lay = QVBoxLayout(dlg)
        lay.setSpacing(12)
        lay.setContentsMargins(24, 24, 24, 24)

        # Title and version
        title = QLabel(f"<h2>Montaris-X</h2><p>Version {__version__}</p>")
        title.setAlignment(Qt.AlignCenter)
        lay.addWidget(title)

        # Description
        desc = QLabel(
            "Cross-platform ROI editor for scientific microscopy images."
        )
        desc.setAlignment(Qt.AlignCenter)
        desc.setWordWrap(True)
        lay.addWidget(desc)

        # Separator
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        lay.addWidget(line)

        # Credits
        credits_text = (
            "<p><b>Developed by</b> Digin Dominic</p>"
            "<p><b>Acknowledgments</b></p>"
            "<p>Montaris-X was developed in the "
            "<a href='https://www.ed.ac.uk/clinical-brain-sciences'>"
            "Centre for Clinical Brain Sciences</a>, "
            "University of Edinburgh, with support from the "
            "<a href='https://sidb.org.uk/seth-grant/'>Grant Lab</a>.</p>"
            "<p>Special thanks to:</p>"
            "<ul>"
            "<li><b>Prof Seth Grant</b> — Principal Investigator, "
            "Professor of Molecular Neuroscience</li>"
            "<li><b>Nicolas Martinez-Wise</b> — Feature design, testing, and bug reports</li>"
            "<li><b>Jessica Griffiths</b> — Feature design and testing</li>"
            "<li><b>Colin Yuan</b> — Testing and feedback</li>"
            "</ul>"
            "<p>And everyone in the Grant Lab for their continued "
            "feedback and support.</p>"
        )
        credits = QLabel(credits_text)
        credits.setWordWrap(True)
        credits.setOpenExternalLinks(True)
        credits.setTextFormat(Qt.RichText)
        lay.addWidget(credits)

        # License
        license_lbl = QLabel(
            "<p style='color: gray; font-size: 11px;'>"
            "Released under the MIT License.<br>"
            "Copyright \u00a9 2026 Digin Dominic and Montaris-X Contributors</p>"
        )
        license_lbl.setAlignment(Qt.AlignCenter)
        license_lbl.setWordWrap(True)
        lay.addWidget(license_lbl)

        btn_box = QDialogButtonBox(QDialogButtonBox.Ok)
        btn_box.accepted.connect(dlg.accept)
        lay.addWidget(btn_box)
        dlg.exec()

    def _take_app_screenshot(self):
        """Save a full-window screenshot for demonstration purposes."""
        from datetime import datetime
        default_name = f"montaris_screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Screenshot", os.path.join(self._last_dir(), default_name),
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;All Files (*)",
        )
        if not path:
            return
        self._update_last_dir(path)
        pixmap = self.grab()
        pixmap.save(path)
        self.toast.show("Screenshot saved", "success")

    def _export_diagnostics(self):
        import json
        from datetime import datetime
        from montaris.core.event_logger import EventLogger
        default_name = f"montaris_diagnostics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Diagnostics", os.path.join(self._last_dir(), default_name),
            "JSON Files (*.json);;All Files (*)",
        )
        if not path:
            return
        self._update_last_dir(path)
        data = EventLogger.instance().export_json(app=self)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        self.toast.show(f"Exported {data['session']['total_events']} events", "success")

    def _view_instructions(self):
        text = getattr(self, '_last_instructions_text', None)
        if text is None:
            QMessageBox.information(self, "Info", "No instructions loaded yet.")
            return
        # Reuse existing window if still open
        existing = getattr(self, '_instructions_dlg', None)
        if existing is not None:
            try:
                if existing.isVisible():
                    existing.raise_()
                    existing.activateWindow()
                    return
            except RuntimeError:
                # C++ object deleted (WA_DeleteOnClose)
                self._instructions_dlg = None
        dlg = QDialog(self)
        dlg.setWindowTitle("Instructions")
        dlg.resize(800, 600)
        dlg.setModal(False)
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        layout = QVBoxLayout(dlg)
        te = QTextEdit()
        te.setReadOnly(True)
        te.setPlainText(text)
        layout.addWidget(te)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(dlg.close)
        layout.addWidget(bb)
        self._instructions_dlg = dlg
        dlg.show()

    def clear_active_roi(self):
        """Remove selected ROI(s), or the active ROI if none selected."""
        try:
            selected = self.canvas._selection.layers
            if not selected:
                layer = self.canvas._active_layer
                if layer and getattr(layer, 'is_roi', False) and layer in self.layer_stack.roi_layers:
                    selected = [layer]
            if not selected:
                return
            # Get indices to remove (reverse order to avoid shifting)
            indices = []
            for layer in selected:
                if layer in self.layer_stack.roi_layers:
                    indices.append(self.layer_stack.roi_layers.index(layer))
            if not indices:
                return
            first_idx = min(indices)
            # Build undo entries before removing
            entries = []
            for idx in sorted(indices):
                if 0 <= idx < len(self.layer_stack.roi_layers):
                    entries.append((idx, self.layer_stack.roi_layers[idx]))
            # The ROI to select afterwards: the next survivor down the list
            # as shown (A-Z when sorted), else the nearest one above it. In
            # stack order this is the same ROI the stack rule below picks.
            removed_ids = {id(l) for _, l in entries}
            shown = self.layer_panel.shown_rois()
            hit = [i for i, r in enumerate(shown) if id(r) in removed_ids]
            next_roi = None
            if hit:
                below = [r for r in shown[hit[0] + 1:] if id(r) not in removed_ids]
                above = [r for r in shown[:hit[0]] if id(r) not in removed_ids]
                next_roi = below[0] if below else (above[-1] if above else None)
            # Build the undo command FIRST — it snapshots 3D voxels + meta
            # while the labels volume still carries them. Releasing before
            # the snapshot would leave undo with nothing to restore.
            undo_cmd = None
            if entries:
                from montaris.core.undo import RemoveROIUndoCommand
                undo_cmd = RemoveROIUndoCommand(self.layer_stack, entries)
            # Drop voxels + meta so the 3D overlay stops rendering the ROI.
            self._release_volume_labels_for(layer for _, layer in entries)
            # Block signals during batch removal to prevent cascading updates
            # on stale layer references
            self.canvas._active_layer = None
            self.canvas._selection._layers.clear()  # silent clear, no signal
            # Batch remove
            for idx in sorted(indices, reverse=True):
                if 0 <= idx < len(self.layer_stack.roi_layers):
                    self.layer_stack.roi_layers.pop(idx)
            if undo_cmd is not None:
                self.undo_stack.push(undo_cmd)
            # Now emit signals after state is consistent
            self.layer_stack.changed.emit()
            # Select adjacent ROI if available
            if hit:
                if next_roi is not None:
                    self.canvas.set_active_layer(next_roi)
            elif self.layer_stack.roi_layers:
                # None of the deleted ROIs was listed (a hidden 2D ROI while
                # the 3D viewer is open): keep the stack rule.
                new_idx = min(first_idx, len(self.layer_stack.roi_layers) - 1)
                self.canvas.set_active_layer(self.layer_stack.roi_layers[new_idx])
            self.canvas.refresh_overlays()
            self.layer_panel.refresh()
            self.properties_panel.set_layer(self.canvas._active_layer)
            if self._view3d_panel is not None:
                self._view3d_panel.refresh_labels()
        except Exception:
            import traceback
            traceback.print_exc()

    def _release_volume_labels_for(self, layers):
        """Zero voxels + drop meta for any VolumeROILayers in ``layers``.

        Centralized so every delete path (clear_active_roi, _clear_all, the
        unused _on_roi_removed) uses the same cleanup and the vispy labels
        overlay stays consistent with the sidebar.
        """
        for layer in layers:
            if not getattr(layer, 'is_volume', False):
                continue
            doc = getattr(layer, '_doc', None)
            lid = getattr(layer, 'label_id', None)
            if doc is not None and lid is not None:
                doc.release_label_id(int(lid))

    def _on_edit_recorded(self, _command):
        """Every edit, undo and redo goes through the undo stack: keep the
        selected ROI's pixel count in the properties panel up to date --
        once the event loop runs, when the tool has finished its redraw
        (some tools record the edit before refreshing the ROI's bounds)."""
        timer = getattr(self, '_pixel_count_timer', None)
        if timer is None:
            timer = self._pixel_count_timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(self._refresh_pixel_count)
        timer.start(0)

    def _refresh_pixel_count(self):
        panel = getattr(self, 'properties_panel', None)
        if panel is not None:
            panel.refresh_pixel_count()

    def undo(self):
        # If polygon tool is mid-drawing, undo last vertex instead
        tool = self.canvas._tool
        if (tool is not None and getattr(tool, 'name', None) == 'Polygon'
                and getattr(tool, '_vertices', None)):
            tool._vertices.pop()
            if tool._vertices:
                self.canvas.draw_polygon_preview(tool._vertices)
            else:
                self.canvas.clear_polygon_preview()
            return
        cmd = self.undo_stack.undo()
        if cmd:
            from montaris.core.event_logger import EventLogger
            EventLogger.instance().log("undo", "undo", bytes=getattr(cmd, 'byte_size', 0))
            self._refresh_affected_layers(cmd)
            # Rebuild the ROI list before selecting: an added/restored ROI
            # has no row yet, and the rows must match the stack for the
            # selected ROI's row to be found (in either list order).
            self.layer_panel.refresh()
            self._auto_select_roi_from_command(cmd)
            self._refresh_tool_after_undo()

    def redo(self):
        cmd = self.undo_stack.redo()
        if cmd:
            from montaris.core.event_logger import EventLogger
            EventLogger.instance().log("undo", "redo", bytes=getattr(cmd, 'byte_size', 0))
            self._refresh_affected_layers(cmd)
            # Rebuild the ROI list before selecting: an added/restored ROI
            # has no row yet, and the rows must match the stack for the
            # selected ROI's row to be found (in either list order).
            self.layer_panel.refresh()
            self._auto_select_roi_from_command(cmd)
            self._refresh_tool_after_undo()

    def _refresh_tool_after_undo(self):
        """Clear and rebuild active tool visuals at the correct position.

        After undo/redo, tool overlays (transform handles, move marching
        ants) may reflect the pre-undo state. This clears them and
        rebuilds from the current (post-undo) layer data.
        """
        tool = self.canvas._tool
        if tool is None:
            return

        # Purge deleted ROIs from selection before rebuilding
        self.canvas._clean_stale_selection()

        layer = self.canvas._active_layer
        if layer is None or not getattr(layer, 'is_roi', False):
            # No active ROI — just clear any stale visuals
            if hasattr(tool, '_clear_handles'):
                tool._clear_handles(self.canvas)
            return

        # TransformTool: full reset + rebuild handles at undone bbox
        if hasattr(tool, '_show_handles'):
            tool._clear_handles(self.canvas)
            target = [layer]
            if hasattr(tool, '_get_target_layers'):
                target = tool._get_target_layers(layer, self.canvas)
            live_rois = set(id(r) for r in self.canvas.layer_stack.roi_layers)
            target = [t for t in target if id(t) in live_rois]
            if not target:
                return
            bbox = tool._compute_union_bbox(target)
            if bbox is not None:
                tool._target_layers = target
                tool._canvas = self.canvas
                tool._rotation = 0.0
                tool._show_handles(bbox, self.canvas)

        # MoveTool: full reset (clears ants + component state) then rebuild
        elif hasattr(tool, '_show_marching_ants_multi'):
            tool._clear_handles(self.canvas)
            sel = self.canvas._selection.layers
            layers = sel if sel else [layer]
            visible = [l for l in layers
                       if getattr(l, 'is_roi', False) and l.get_bbox() is not None]
            if visible:
                tool._show_marching_ants_multi(visible, self.canvas)

    @staticmethod
    def _contains_structural_cmd(cmd):
        """Recursively check if cmd contains an AddROI or RemoveROI command."""
        from montaris.core.undo import (
            AddROIUndoCommand, RemoveROIUndoCommand, AddVolumeROIUndoCommand,
        )
        if isinstance(cmd, (AddROIUndoCommand, RemoveROIUndoCommand,
                            AddVolumeROIUndoCommand)):
            return True
        if hasattr(cmd, 'commands'):
            return any(MontarisApp._contains_structural_cmd(c) for c in cmd.commands)
        return False

    @staticmethod
    def _contains_volume_cmd(cmd):
        """Recursively check if cmd mutates labels_3d (paint/erase/fill)."""
        from montaris.core.undo import (
            VolumeStrokeUndoCommand, VolumeFillUndoCommand,
            AddVolumeROIUndoCommand,
        )
        if isinstance(cmd, (VolumeStrokeUndoCommand, VolumeFillUndoCommand,
                            AddVolumeROIUndoCommand)):
            return True
        if hasattr(cmd, 'commands'):
            return any(MontarisApp._contains_volume_cmd(c) for c in cmd.commands)
        return False

    def _refresh_affected_layers(self, cmd):
        """Refresh only the layers affected by an undo/redo command."""
        from montaris.core.undo import AddROIUndoCommand, RemoveROIUndoCommand
        # 3D commands need the vispy labels overlay rebuilt; a 2D refresh
        # alone would leave the 3D panel out of sync with labels_3d.
        if self._contains_volume_cmd(cmd):
            self.canvas.refresh_overlays()
            if self._view3d_panel is not None:
                self._view3d_panel.refresh_labels()
            return
        if isinstance(cmd, (AddROIUndoCommand, RemoveROIUndoCommand)):
            # ROI added/removed — need full refresh
            self.canvas.refresh_overlays()
            if self._view3d_panel is not None:
                self._view3d_panel.refresh_labels()
            return

        # Compound that contains an AddROI (create+first-edit merge) also
        # needs full refresh so the overlay is properly added/removed.
        if self._contains_structural_cmd(cmd):
            self.canvas.refresh_overlays()
            if self._view3d_panel is not None:
                self._view3d_panel.refresh_labels()
            return

        layers = set()
        if hasattr(cmd, 'commands'):
            # CompoundUndoCommand
            for sub in cmd.commands:
                if hasattr(sub, 'roi_layer') and sub.roi_layer is not None:
                    layers.add(sub.roi_layer)
        elif hasattr(cmd, '_entries'):
            # SnapshotUndoCommand (entries are 4-tuples: layer, bbox, old, new)
            for entry in cmd._entries:
                layers.add(entry[0])
        elif hasattr(cmd, 'roi_layer') and cmd.roi_layer is not None:
            layers.add(cmd.roi_layer)

        if layers:
            for layer in layers:
                self.canvas.refresh_active_overlay(layer)
        else:
            self.canvas.refresh_overlays()

    def _auto_select_roi_from_command(self, cmd):
        """Switch active layer to the ROI affected by an undo/redo command."""
        roi = getattr(cmd, 'roi_layer', None)
        if roi is None:
            if self.canvas._active_layer:
                self.properties_panel.set_layer(self.canvas._active_layer)
            return
        # Find index and switch
        try:
            idx = self.layer_stack.roi_layers.index(roi)
        except ValueError:
            # ROI was removed (e.g. undo of add) — clear if it was active
            if self.canvas._active_layer is roi:
                self.canvas._active_layer = None
                self.canvas._selection._layers.clear()
                self.properties_panel.set_layer(None)
            elif self.canvas._active_layer:
                self.properties_panel.set_layer(self.canvas._active_layer)
            return
        self.canvas.set_active_layer(roi)
        self.properties_panel.set_layer(roi)
        # Update layer panel selection (the ROI's row, wherever an A-Z sort put it)
        row = self.layer_panel.row_for_roi_index(idx)
        self.layer_panel._updating = True
        self.layer_panel.list_widget.setCurrentRow(row)
        self.layer_panel._updating = False

    def _restore_state(self):
        geom = self.settings.value("geometry")
        if geom:
            self.restoreGeometry(geom)
            # Clamp restored geometry to available screen to avoid Qt warnings
            screen = self.screen() or QApplication.primaryScreen()
            if screen:
                avail = screen.availableGeometry()
                fg = self.frameGeometry()
                if fg.width() > avail.width() or fg.height() > avail.height():
                    w = min(fg.width(), avail.width())
                    h = min(fg.height(), avail.height())
                    self.resize(w, h)
                # Also ensure window isn't positioned off-screen
                pos = self.pos()
                x = max(avail.x(), min(pos.x(), avail.right() - self.width()))
                y = max(avail.y(), min(pos.y(), avail.bottom() - self.height()))
                if pos.x() != x or pos.y() != y:
                    self.move(x, y)
        state = self.settings.value("windowState")
        if state:
            self.restoreState(state)
        # restoreState may make toolbars visible from saved state.
        # Force: docks expanded, toolbars hidden on launch.
        self._left_toolbar.setVisible(False)
        self._left_collapsed = False
        for d in [self._tool_dock, self._minimap_dock]:
            d.setVisible(True)

        self._right_toolbar.setVisible(False)
        self._right_collapsed = False
        for d in [self._layer_dock, self._details_dock]:
            d.setVisible(True)

        # Restore JIT acceleration setting
        try:
            from montaris.core.accel import set_enabled, HAS_NUMBA, is_enabled
            use_jit = self.settings.value("use_jit_accel", True, type=bool)
            set_enabled(use_jit and HAS_NUMBA)
            self._accel_act.setChecked(is_enabled())
        except ImportError:
            self._accel_act.setChecked(False)

        # Restore Settings menu preferences
        self._student_session_act.setChecked(
            self.settings.value("student_session", False, type=bool))
        self._save_progress_act.setChecked(
            self.settings.value("save_progress", False, type=bool))

        # Restore Flip/Rotate on Load
        self._flip_on_load_act.setChecked(
            self.settings.value("flip_on_load", False, type=bool))
        self._rotate_on_load_act.setChecked(
            self.settings.value("rotate_on_load", False, type=bool))

        # Restore theme selection (check radio button; theme itself applied at startup)
        saved_theme = self.settings.value("theme", "dark")
        for act in self._theme_group.actions():
            if act.data() == saved_theme:
                act.setChecked(True)
                break

    def _apply_dock_widths(self):
        """Set compact right sidebar width after layout is ready."""
        right_docks = [self._layer_dock, self._details_dock]
        self.resizeDocks(right_docks, [220] * len(right_docks), Qt.Horizontal)

    def closeEvent(self, event):
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("windowState", self.saveState())
        self.settings.setValue("student_session", self._student_session_act.isChecked())
        self.settings.setValue("save_progress", self._save_progress_act.isChecked())
        self.settings.setValue("flip_on_load", self._flip_on_load_act.isChecked())
        self.settings.setValue("rotate_on_load", self._rotate_on_load_act.isChecked())
        checked_theme = self._theme_group.checkedAction()
        self.settings.setValue("theme", checked_theme.data() if checked_theme else "dark")
        from montaris.core.workers import shutdown_pool
        shutdown_pool()
        super().closeEvent(event)


def _xcb_is_viable():
    """Return True if Qt's xcb platform plugin can load here.

    Qt 6.5+ refuses xcb without libxcb-cursor0. ldconfig is cheap.
    """
    if sys.platform != "linux":
        return False
    import shutil
    ldconfig = shutil.which("ldconfig")
    if not ldconfig:
        return False
    try:
        import subprocess
        out = subprocess.check_output(
            [ldconfig, "-p"], stderr=subprocess.DEVNULL, timeout=2, text=True,
        )
    except Exception:
        return False
    return "libxcb-cursor.so.0" in out


def _apply_gpu_selection(args):
    """Set GPU offload env vars and choose the Qt platform plugin.

    Runs once, guarded by the MONTARIS_GPU_PREFERENCE env var so it is
    idempotent when the module is reached twice (e.g. via ``python -m
    montaris`` which delegates to us here).
    """
    if "MONTARIS_GPU_PREFERENCE" in os.environ:
        return

    from montaris import gpu_select

    enable = True if args.gpu is None else args.gpu

    if args.list_gpus:
        gpus = gpu_select.list_gpus()
        chosen_idx = None
        if enable:
            pick = (gpu_select.pick_discrete(gpus) if args.gpu_index is None
                    else next((g for g in gpus if g.index == args.gpu_index), None))
            if pick is not None:
                chosen_idx = pick.index
        print(gpu_select.format_list(gpus, chosen_index=chosen_idx))
        sys.exit(0)

    status = gpu_select.apply_selection(enable=enable, index=args.gpu_index)
    print(f"[Montaris-X] {status['reason']}", file=sys.stderr)

    if args.platform == "xcb":
        if _xcb_is_viable():
            os.environ["QT_QPA_PLATFORM"] = "xcb"
            print("[Montaris-X] Forcing XWayland (QT_QPA_PLATFORM=xcb)",
                  file=sys.stderr)
        else:
            print("[Montaris-X] --xwayland requested but xcb is not viable "
                  "(install libxcb-cursor0). Falling back to default.",
                  file=sys.stderr)
    elif args.platform == "wayland":
        os.environ["QT_QPA_PLATFORM"] = "wayland"
    elif (enable
          and sys.platform == "linux"
          and os.environ.get("XDG_SESSION_TYPE") == "wayland"
          and os.environ.get("DISPLAY")
          and status.get("chosen")
          and status["chosen"].vendor == "nvidia"):
        if _xcb_is_viable():
            os.environ["QT_QPA_PLATFORM"] = "xcb"
            print("[Montaris-X] Switching to XWayland to honor NVIDIA offload. "
                  "Pass --stay-wayland to keep Wayland.", file=sys.stderr)
        else:
            print("[Montaris-X] Wayland compositor may ignore NVIDIA offload. "
                  "For guaranteed dGPU rendering, install libxcb-cursor0 "
                  "(sudo apt install libxcb-cursor0) and relaunch.",
                  file=sys.stderr)


def _install_crash_handler(dump_dir):
    """Install a global exception hook that writes crash dumps to *dump_dir*.

    Captures:
    - Python exceptions (sys.excepthook)
    - C-level segfaults (faulthandler)
    - Unhandled exceptions in Qt slots (sys.unraisablehook)
    """
    import traceback as _tb
    import faulthandler as _fh
    os.makedirs(dump_dir, exist_ok=True)

    # Persistent file for faulthandler (segfaults)
    _fh_path = os.path.join(dump_dir, "segfault.log")
    _fh_file = open(_fh_path, 'w')
    _fh.enable(file=_fh_file, all_threads=True)

    _original_hook = sys.excepthook

    def _crash_hook(exc_type, exc_value, exc_tb):
        ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        dump_path = os.path.join(dump_dir, f"crash_{ts}.log")
        try:
            lines = _tb.format_exception(exc_type, exc_value, exc_tb)
            with open(dump_path, 'w') as f:
                f.write(f"Montaris-X crash dump — {datetime.now().isoformat()}\n")
                f.write(f"Python {sys.version}\n")
                f.write(f"Platform: {sys.platform}\n\n")
                f.write("".join(lines))
            print(f"\n[CRASH] Dump written to: {dump_path}", file=sys.stderr)
            print("".join(lines), file=sys.stderr)
        except Exception:
            pass
        _original_hook(exc_type, exc_value, exc_tb)

    sys.excepthook = _crash_hook

    # Catch exceptions swallowed by Qt slots (shows as "unraisable")
    _original_unraisable = getattr(sys, 'unraisablehook', None)

    def _unraisable_hook(unraisable):
        ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        dump_path = os.path.join(dump_dir, f"unraisable_{ts}.log")
        try:
            lines = _tb.format_exception(
                type(unraisable.exc_value), unraisable.exc_value,
                unraisable.exc_traceback,
            )
            with open(dump_path, 'w') as f:
                f.write(f"Montaris-X unraisable exception — {datetime.now().isoformat()}\n")
                f.write(f"Object: {unraisable.object}\n")
                f.write(f"Message: {unraisable.err_msg}\n\n")
                f.write("".join(lines))
            print(f"\n[UNRAISABLE] Dump written to: {dump_path}", file=sys.stderr)
            print("".join(lines), file=sys.stderr)
        except Exception:
            pass
        if _original_unraisable:
            _original_unraisable(unraisable)

    sys.unraisablehook = _unraisable_hook


def main():
    import argparse

    parser = argparse.ArgumentParser(
        prog="montaris",
        description="Montaris-X — PySide6 ROI editor for scientific images",
    )
    parser.add_argument(
        "--crash-dump", metavar="DIR",
        help="Enable crash dump logging to DIR (creates dir if needed)",
    )
    parser.add_argument(
        "--crash-dump-default", action="store_true",
        help="Enable crash dump logging to ~/.montaris/crash_dumps/",
    )
    gpu_group = parser.add_argument_group("GPU")
    gpu_excl = gpu_group.add_mutually_exclusive_group()
    gpu_excl.add_argument(
        "--gpu", dest="gpu", action="store_true", default=None,
        help="Prefer the discrete GPU (default)",
    )
    gpu_excl.add_argument(
        "--no-gpu", dest="gpu", action="store_false",
        help="Use the compositor's default (integrated) GPU",
    )
    gpu_group.add_argument(
        "--gpu-index", type=int, metavar="N", default=None,
        help="Prefer GPU at index N (see --list-gpus)",
    )
    gpu_group.add_argument(
        "--list-gpus", action="store_true",
        help="Print detected GPUs and exit",
    )
    platform_excl = gpu_group.add_mutually_exclusive_group()
    platform_excl.add_argument(
        "--xwayland", dest="platform", action="store_const", const="xcb",
        default=None,
        help="Force Qt to use XWayland (xcb); needed for NVIDIA offload on "
             "Wayland. Requires libxcb-cursor0.",
    )
    platform_excl.add_argument(
        "--stay-wayland", dest="platform", action="store_const", const="wayland",
        help="Disable the automatic XWayland fallback even when a dGPU is "
             "requested.",
    )
    args, qt_args = parser.parse_known_args()

    # GPU/platform selection MUST happen before QApplication() is constructed
    # so the offload env vars and QT_QPA_PLATFORM land before Qt chooses a
    # platform plugin and the GL vendor library.
    _apply_gpu_selection(args)

    # Windows: set AppUserModelID so taskbar uses our icon, not Python's
    if sys.platform == 'win32':
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('montaris.montaris-x')
        except Exception:
            pass

    dump_dir = args.crash_dump
    if not dump_dir and args.crash_dump_default:
        dump_dir = os.path.join(os.path.expanduser("~"), ".montaris", "crash_dumps")
    if dump_dir:
        _install_crash_handler(dump_dir)
        print(f"[Montaris-X] Crash dumps enabled → {dump_dir}", file=sys.stderr)

    app = QApplication([sys.argv[0]] + qt_args)
    app.setApplicationName("Montaris-X")
    app.setOrganizationName("Montaris")

    _logo = os.path.join(os.path.dirname(__file__), "assets", "logo.png")
    if os.path.exists(_logo):
        app.setWindowIcon(QIcon(_logo))

    _settings = QSettings("Montaris", "Montaris-X")
    _theme = _settings.value("theme", "dark")
    if _theme == "light":
        apply_light_theme(app)
    elif _theme == "system":
        apply_system_theme(app)
    else:
        apply_dark_theme(app)
    window = MontarisApp()
    window.show()

    # Background warmup of JIT kernels
    try:
        from montaris.core.accel import warmup, HAS_NUMBA
        if HAS_NUMBA:
            from montaris.core.workers import get_pool
            get_pool().submit(warmup)
    except ImportError:
        pass

    sys.exit(app.exec())
