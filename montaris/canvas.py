import time
import numpy as np
from PySide6.QtWidgets import (
    QGraphicsView, QGraphicsScene, QGraphicsPixmapItem,
    QGraphicsEllipseItem, QGraphicsItem, QLabel, QWidget,
    QHBoxLayout, QVBoxLayout, QPushButton,
)
from PySide6.QtCore import Qt, Signal, QRectF, QPointF, QTimer, QTimeLine
from PySide6.QtGui import (
    QPixmap, QImage, QColor, QPainter, QPen, QPolygonF, QBrush, QPainterPath,
    QTransform, QGuiApplication,
)
from montaris.core.selection import SelectionModel
from montaris.core.busy import busy_cursor, should_process_events
from montaris import theme as _theme


# ------------------------------------------------------------------
# Mutable QImage overlay — avoids QPixmap COW and full-scene updates
# ------------------------------------------------------------------

class _ROIOverlayItem(QGraphicsItem):
    """Lightweight ROI overlay that paints from a mutable QImage.

    Unlike QGraphicsPixmapItem, QPainter on image() modifies in-place
    (no copy-on-write), and updateDirty() invalidates only the changed
    sub-region instead of the entire bounding rect.
    """
    def __init__(self):
        super().__init__()
        self._image = None
        self._rect = QRectF()
        self._clip_rect = None  # image bounds in scene coords for OOB clipping
        self.setAcceptedMouseButtons(Qt.NoButton)

    def setImage(self, image):
        old = self._rect
        self._rect = QRectF(0, 0, image.width(), image.height())
        if old != self._rect:
            self.prepareGeometryChange()
        self._image = image
        self.update()

    def setClipRect(self, scene_rect):
        """Set the image boundary rect (in scene coords) for clipping."""
        self._clip_rect = scene_rect

    def image(self):
        return self._image  # same object, no copy

    def boundingRect(self):
        return self._rect

    def paint(self, painter, option, widget=None):
        if self._image:
            if self._clip_rect is not None:
                # Convert scene clip rect to item-local coords
                local_clip = self.mapRectFromScene(self._clip_rect).toAlignedRect()
                painter.setClipRect(local_clip)
            exposed = option.exposedRect.toAlignedRect() & self._image.rect()
            if not exposed.isEmpty():
                painter.drawImage(exposed, self._image, exposed)

    def updateDirty(self, rect):
        """Invalidate only the dirty sub-region."""
        self.update(rect)


# ------------------------------------------------------------------
# Canvas
# ------------------------------------------------------------------

# Above this many pixels, adjustment sliders redraw only the part in view
# (single view and composite), then the whole image once the slider rests.
LARGE_IMAGE_PIXELS = 4_000_000

# Thick outlines are computed in blocks of this many pixels per side (plus a
# halo), so a whole-section ROI box never needs a distance map of its full size.
_THICK_EDGE_BLOCK = 2048

# Window systems where QPixmap.fromImage converts Grayscale8 / RGB888 /
# RGBA8888 into the pixmap's own 32-bit format (new pixels), so the QImage can
# wrap numpy memory without a copy -- on xcb only with a 24/32-bit screen (an
# 8-bit grey X visual keeps Grayscale8). Elsewhere (e.g. a 24-bit linuxfb
# screen) it could keep the wrapped buffer, so numpy_to_qpixmap copies first.
# macOS ("cocoa") and Wayland were not checked, so they keep the copy.
_PIXMAP_CONVERTS_ON = frozenset({"windows", "xcb", "offscreen"})

# The background image sits below every ROI item, including the stationary
# remainder a Move/Transform gesture puts one step below its ROI (z - 1 >= 0).
_IMAGE_Z = -1


class ImageCanvas(QGraphicsView):
    cursor_moved = Signal(int, int, str)
    viewport_changed = Signal()

    def __init__(self, layer_stack, parent=None):
        super().__init__(parent)
        self.layer_stack = layer_stack
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self._image_item = None       # QGraphicsPixmapItem for the image
        self._image_preview_item = None  # child of _image_item: slider preview
        self._roi_items = {}          # id(roi) -> _ROIOverlayItem (tight bbox)
        self._polygon_item = None
        self._polygon_close_marker = None
        self._brush_preview = None
        self._stamp_preview = None

        # Throttled partial refresh for large brush strokes
        self._pending_dirty = {}  # id(layer) -> (layer, (y1, y2, x1, x2))
        self._dirty_timer = QTimer(self)
        self._dirty_timer.setSingleShot(True)
        self._dirty_timer.setInterval(16)  # ~60fps max
        self._dirty_timer.timeout.connect(self._flush_dirty)
        # While a brush/eraser stroke is in progress the partial-flush
        # path skips the thick-edge recompute (tens of ms per flush at
        # low zoom = mid-drag stutter every few mouse-move events) and
        # falls back to the cheap solid-tile path. The proper thick
        # edge is rendered once on release via ``refresh_dirty_region``.
        # brush/eraser ``on_press`` set this; ``on_release`` clears it.
        self._stroke_in_progress = False

        self._tint_color = None
        self._adjustments = None  # ImageAdjustments applied at display time
        self._display_cache = None  # cached uint8 display copy for fast LUT
        self._tool = None
        self._active_layer = None
        self._is_panning = False
        self._last_pan_pos = None
        self._space_held = False
        self._last_scene_pos = None  # track for brush cursor refresh

        # Multi-selection
        self._selection = SelectionModel(self)
        self._selection_highlight_items = []
        self._selection.changed.connect(self._on_selection_changed)
        self.layer_stack.changed.connect(self._clean_stale_selection)

        self.setRenderHint(QPainter.SmoothPixmapTransform, False)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setBackgroundBrush(_theme.canvas_background())
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)

        # HUD overlay (E.23)
        self._hud_label = QLabel(self)
        self._hud_label.setStyleSheet(_theme.hud_label_style())
        self._hud_label.move(6, 6)
        self._hud_label.setText("I: (-, -)  Z: 100%")
        self._hud_label.show()

        # Selection pulse timer (G.23)
        self._pulse_timer = None

        self._prev_selected_ids = set()
        self._in_set_active_layer = False  # re-entrancy guard

        # Prevent re-entrant refresh
        self._refreshing = False
        # ROIs shown/hidden while a full refresh was pumping events:
        # id -> roi, redone once that refresh returns
        self._deferred_roi_visibility = {}
        # True while a full refresh's threaded path pumps events (a user
        # action can run then). A change made then (a full-refresh request,
        # or a selection redraw for another selection, active ROI, LOD or
        # outline width than _refresh_selection_state) sets
        # _replay_full_refresh: one more full refresh runs when this one
        # returns, so its older results never stick.
        self._refresh_pumping = False
        self._replay_full_refresh = False
        # (selected ids, active id, LOD, outline px) a pumping full refresh
        # drew with; None outside one
        self._refresh_selection_state = None

        # LOD / viewport culling state
        self._roi_stale = set()       # ROI ids needing rasterization when visible
        self._roi_lod = {}            # id(roi) -> current LOD level
        self._roi_lod_pending = set() # ROI ids queued for LOD re-rasterization
        self._last_lod_level = 0
        # Outline width (px) every drawn outline shares: set by a full
        # refresh_overlays(), None once a selective render (one ROI, an edge
        # tile, or Transform All's worker rebuild) draws an outline at
        # another width (_note_outline_width).
        self._last_full_boundary_px = None
        self._lod_timer = None        # debounce timer for viewport changes
        self.viewport_changed.connect(self._schedule_viewport_lod_check)

        # Rasterization progress bar (bottom of canvas)
        from PySide6.QtWidgets import QProgressBar
        self._progress_bar = QProgressBar(self)
        self._progress_bar.setFixedHeight(4)
        self._progress_bar.setTextVisible(False)
        self._progress_bar.setStyleSheet(
            "QProgressBar { background: transparent; border: none; }"
            "QProgressBar::chunk { background: #00b4ff; }"
        )
        self._progress_bar.hide()
        self._progress_hide_timer = QTimer(self)
        self._progress_hide_timer.setSingleShot(True)
        self._progress_hide_timer.timeout.connect(self._progress_bar.hide)

        # Empty-state hint overlay
        self._empty_hint = QLabel(self)
        self._empty_hint.setText("Open an image to begin\nFile > Open Image(s)")
        self._empty_hint.setAlignment(Qt.AlignCenter)
        self._empty_hint.setStyleSheet(_theme.empty_state_style())
        self._empty_hint.show()

        # Floating control bars (one per corner)
        self._floating_btns = []  # all floating buttons for theme refresh
        self._editing_locked = False
        self._zoom_bar = self._build_zoom_bar()       # bottom-right
        self._view_bar = self._build_view_bar()        # top-left (below HUD)
        self._edit_bar = self._build_edit_bar()        # top-right
        self._roi_bar = self._build_roi_bar()          # bottom-left

    # ------------------------------------------------------------------
    # Tool / layer management
    # ------------------------------------------------------------------

    _PAINT_TOOLS = {'Brush', 'Eraser', 'Polygon', 'Bucket Fill',
                     'Rectangle', 'Circle', 'Stamp',
                     'Transform (selected)', 'Transform All'}

    def refresh_theme(self):
        """Update canvas visuals after a theme switch."""
        self.setBackgroundBrush(_theme.canvas_background())
        self._hud_label.setStyleSheet(_theme.hud_label_style())
        self._empty_hint.setStyleSheet(_theme.empty_state_style())
        # Floating bars
        bar_style = _theme.zoom_bar_style()
        btn_style = _theme.zoom_bar_button_style()
        for bar in (self._zoom_bar, self._view_bar, self._edit_bar, self._roi_bar):
            bar.setStyleSheet(bar_style)
        for b in self._floating_btns:
            b.setStyleSheet(btn_style)
            if hasattr(b, '_qta_name'):
                try:
                    import qtawesome as qta
                    color = '#ffffff' if _theme.is_dark() else '#111'
                    b.setIcon(qta.icon(b._qta_name, color=color))
                except ImportError:
                    pass
        self._zb_pct.setStyleSheet(_theme.zoom_bar_pct_style())

    def _abort_active_stroke(self):
        """Force-end any in-progress paint stroke and reset the canvas
        + tool flags. Called from ``set_tool`` and any code path that
        invalidates the current tool/layer (image close, document
        switch). Idempotent — safe to call when no stroke is active.
        """
        self._stroke_in_progress = False
        old = getattr(self, "_tool", None)
        if old is not None:
            # Clear the tool-local "drag in progress" flags so a
            # missed-release or tool-switch-mid-drag doesn't leave
            # ``on_move`` from another event keep painting.
            for attr in ("_painting", "_erasing", "_stamping"):
                if hasattr(old, attr):
                    setattr(old, attr, False)

    def set_tool(self, tool):
        t0 = time.perf_counter()
        # Abort any in-progress brush/eraser/stamp stroke before swapping
        # tools. Without this, a mid-drag tool switch would never clear
        # ``_stroke_in_progress`` (the old tool's ``on_release`` is the
        # only path that does), and every subsequent dirty-region
        # refresh would silently take the solid-tile path even in
        # boundary/outline modes — Codex review HIGH (stuck-state bug).
        self._abort_active_stroke()
        # Clean up old tool's scene items (e.g. transform handles)
        old = self._tool
        if old is not None and hasattr(old, '_clear_handles'):
            old._clear_handles(self)
        # When leaving an "All" tool, clear the global selection so outlines
        # don't linger over every ROI after the tool is deselected.
        # Silent clear first (avoids cascade while old tool is still set);
        # deferred signal emission after new tool is fully set up so that
        # layer panel, status bar, etc. sync to the empty selection.
        old_name = getattr(old, 'name', None)
        _leaving_all_tool = old_name in ('Move All', 'Transform All')
        _needs_selection_sync = _leaving_all_tool and bool(self._selection._layers)
        if _leaving_all_tool:
            # Always clear active layer when leaving an "All" tool, even if
            # Esc already emptied the selection — prevents stale _active_layer
            # from being passed into the new tool's on_activate.
            self._selection._layers.clear()
            self._active_layer = None
            self._update_selection_highlights()
        # Set new tool BEFORE flatten so events during slow ops use correct tool
        self._tool = tool
        self.hide_brush_preview()
        self._hide_stamp_preview()
        self._update_cursor()
        _t1 = time.perf_counter()
        # Flatten offsets when switching to paint/transform tools
        if tool is not None and getattr(tool, 'name', None) in self._PAINT_TOOLS:
            self._flatten_all_offsets()
        _t2 = time.perf_counter()
        if tool is not None and hasattr(tool, 'on_activate'):
            tool.on_activate(self._active_layer, self)
        _t3 = time.perf_counter()
        # Now emit selection changed so layer panel / status bar sync
        if _needs_selection_sync:
            self._selection.changed.emit(self._selection._layers)
        from montaris.core.event_logger import EventLogger
        _log = EventLogger.instance()
        _log.log("tool", "set_tool",
            duration_ms=(time.perf_counter() - t0) * 1000,
            tool=getattr(tool, 'name', 'None'),
            flatten_ms=(_t2 - _t1) * 1000,
            activate_ms=(_t3 - _t2) * 1000,
            setup_ms=(_t1 - t0) * 1000)
        _log.log_mem("set_tool.done", tool=getattr(tool, 'name', 'None'))

    def _flatten_all_offsets(self):
        """Bake any non-zero layer offsets into masks, preserving undo history."""
        # Fast path: skip busy_cursor (and its processEvents overhead)
        # when no ROIs have offsets — common case for fresh imports.
        if not any(r.offset_x != 0 or r.offset_y != 0
                   for r in self.layer_stack.roi_layers):
            return
        # Capture pre-flatten state for undo
        pre_flatten = []
        with busy_cursor("Flattening layer offsets...", self.window()):
            any_offset = False
            partially_clipped = []
            _last_pe = time.monotonic()
            for roi in self.layer_stack.roi_layers:
                if roi.offset_x != 0 or roi.offset_y != 0:
                    if roi.has_oob_content():
                        partially_clipped.append(roi.name)
                    # Snapshot before flatten
                    bbox = roi.get_bbox()
                    crop = (roi.mask[bbox[0]:bbox[1], bbox[2]:bbox[3]].copy()
                            if bbox is not None else None)
                    old_offset = (roi.offset_x, roi.offset_y)
                    result = roi.flatten_offset()
                    if result:
                        any_offset = True
                        pre_flatten.append((roi, crop, bbox, old_offset))
                    # result=False means fully OOB — offset preserved
                _last_pe = should_process_events(_last_pe)
        if partially_clipped:
            win = self.window()
            if hasattr(win, 'toast'):
                names = ', '.join(partially_clipped[:5])
                if len(partially_clipped) > 5:
                    names += f' (+{len(partially_clipped) - 5} more)'
                win.toast.show(
                    f"OOB pixels clipped: {names}",
                    level="warning"
                )
        if any_offset and pre_flatten:
            from montaris.core.undo import FlattenUndoCommand, _cmd_byte_size
            from montaris.core.multi_undo import CompoundUndoCommand
            flatten_cmd = FlattenUndoCommand(pre_flatten)
            win = self.window()
            if hasattr(win, 'undo_stack'):
                stack = win.undo_stack
                # Merge with previous command so undo reverses both in one step
                if stack._index >= 0:
                    prev = stack._stack[stack._index]
                    stack._total_bytes -= _cmd_byte_size(prev)
                    merged = CompoundUndoCommand([prev, flatten_cmd])
                    stack._stack[stack._index] = merged
                    stack._total_bytes += _cmd_byte_size(merged)
                    stack._changed(merged)      # clipping changed the pixels
                else:
                    stack.push(flatten_cmd)
            self.refresh_overlays()

    def set_active_layer(self, layer):
        t0 = time.perf_counter()
        changed = layer is not self._active_layer
        if changed:
            old = self._active_layer
            # Clear transform/move handles when switching layers
            tool = self._tool
            if tool is not None and hasattr(tool, '_clear_handles'):
                tool._clear_handles(self)
            self._active_layer = layer
            # Compress the old layer now that it's inactive
            if old is not None and hasattr(old, 'compress'):
                old.compress()
            # Sync selection BEFORE tool activation so the tool sees the
            # correct selection state.  Multi-select paths (layer panel
            # Ctrl/Shift-click) already sync _active_layer via
            # _on_selection_changed before reaching here, so `changed`
            # is False and this branch is skipped for those flows.
            if (layer is not None
                    and getattr(layer, 'is_roi', False)
                    and not self._selection.contains(layer)):
                self._in_set_active_layer = True
                try:
                    self._selection.set([layer])
                finally:
                    self._in_set_active_layer = False
            # Ensure newly active ROI is at LOD 0 so dirty compositing aligns.
            # After the selection sync: its highlight pass already renders
            # the new active ROI at LOD 0 (with its selected outline), and
            # this then finds it at full resolution and does nothing, instead
            # of a second full render of a large ROI.
            self._ensure_active_lod0(layer)
            # Re-show bbox for new layer if tool supports it
            if tool is not None and hasattr(tool, 'on_activate'):
                tool.on_activate(layer, self)
        else:
            self._active_layer = layer
        # Always pulse for visual emphasis on selection
        self._pulse_selection()
        from montaris.core.event_logger import EventLogger
        EventLogger.instance().log("tool", "set_active_layer",
            duration_ms=(time.perf_counter() - t0) * 1000)

    def refresh_roi_visibility(self, roi):
        """Show or hide one ROI's overlay after its visibility was toggled.

        Draws only that ROI, as a full refresh_overlays() would draw it
        (hiding draws nothing; an off-screen ROI waits until it is panned into
        view); other ROIs keep what they show. Falls back to a full refresh
        with no image, or when this ROI draws an outline and the outlines on
        screen are at another width. During a full refresh it hides at once
        and redoes the show/hide when that refresh returns.
        """
        rid = id(roi)
        # Queued partial updates for it are superseded: a hidden ROI must not
        # reappear when they drain, and showing renders it whole anyway.
        self._pending_dirty.pop(rid, None)
        self._roi_lod_pending.discard(rid)
        if self._refreshing:
            # A full refresh is pumping events (this is a click during it).
            # Hide now; the refresh skips this ROI's result and the show/hide
            # is redone once it returns.
            self._deferred_roi_visibility[rid] = roi
            item = self._roi_items.get(rid)
            if not roi.visible and item is not None:
                item.setVisible(False)
            return
        if self.layer_stack.image_layer is None:
            self.refresh_overlays()   # no image: every overlay stays hidden
            return
        item = self._roi_items.get(rid)
        if not roi.visible:
            if item is not None:
                item.setVisible(False)
            return
        # The outline width follows the zoom, but a zoom within one LOD level
        # does not re-render outlines. If the outlines on screen are not all
        # at today's width, re-render everything so this one matches them.
        if (self._draws_outline(roi)
                and self._last_full_boundary_px != self._boundary_thickness_px()):
            self.refresh_overlays()
            return
        try:
            index = self.layer_stack.roi_layers.index(roi)
        except ValueError:
            return
        vp_rect = self.mapToScene(self.viewport().rect()).boundingRect()
        use_culling = vp_rect.width() > 0 and vp_rect.height() > 0
        lod = 0
        if roi is not self._active_layer:
            if use_culling and self._roi_off_screen(roi, vp_rect):
                # Off-screen: the viewport check renders it once in view.
                if item is not None:
                    item.setVisible(False)
                self._roi_stale.add(rid)
                return
            lod = self._current_lod_level()
        t0 = time.perf_counter()
        self._refresh_roi_item(roi, index, lod_level=lod)
        self._note_selective_lod(roi, lod)
        self._roi_stale.discard(rid)
        self._report_render((time.perf_counter() - t0) * 1000,
                            "refresh_roi_visibility")

    def _ensure_active_lod0(self, layer):
        """Re-render a newly active ROI at LOD 0 if it's currently at a lower resolution.

        When zoomed out, inactive ROIs are rendered at reduced LOD (e.g. LOD 3 = scale 8x).
        Dirty-region compositing assumes item scale=1, so painting on a scaled item
        causes visual misalignment. This ensures the active layer is always at full res.
        """
        if layer is None or not getattr(layer, 'is_roi', False):
            return
        rid = id(layer)
        item = self._roi_items.get(rid)
        if item is None:
            return
        if item.scale() > 1.0:
            try:
                index = self.layer_stack.roi_layers.index(layer)
            except ValueError:
                return
            self._refresh_roi_item(layer, index, lod_level=0)
            self._roi_lod[rid] = 0

    def _on_selection_changed(self, layers):
        """Sync _active_layer to primary selection and update highlights."""
        _t0 = time.perf_counter()
        # If called from set_active_layer, it already handled tool activation,
        # LOD0, and handle management — just update highlights.
        from_set_active = getattr(self, '_in_set_active_layer', False)
        primary = self._selection.primary
        old = self._active_layer
        if primary is not None and not from_set_active:
            self._active_layer = primary
        self._update_selection_highlights()
        # Ensure newly active ROI is at LOD 0 so dirty compositing aligns.
        # After the highlight pass, which normally renders it at LOD 0
        # already (then this does nothing) -- not before it, which rendered
        # a large ROI at full resolution twice.
        if primary is not None and not from_set_active and primary is not old:
            self._ensure_active_lod0(primary)
        _t1 = time.perf_counter()
        self._pulse_selection()
        if not from_set_active:
            # Notify tool of layer/selection change so it can refresh visuals
            tool = self._tool
            if tool is not None and hasattr(tool, 'on_activate'):
                if primary is not old:
                    # Layer changed: clear old state, show for new
                    if hasattr(tool, '_clear_handles'):
                        tool._clear_handles(self)
                    tool.on_activate(primary, self)
                elif primary is not None:
                    # Same layer but selection changed: refresh
                    tool.on_activate(primary, self)
        _t2 = time.perf_counter()
        from montaris.core.event_logger import EventLogger
        EventLogger.instance().log("tool", "_on_selection_changed",
            duration_ms=(_t2 - _t0) * 1000,
            highlights_ms=(_t1 - _t0) * 1000,
            on_activate_ms=(_t2 - _t1) * 1000,
            n_selected=len(layers))

    def _clean_stale_selection(self):
        """Remove layers from selection that are no longer in the layer stack."""
        current_rois = set(id(r) for r in self.layer_stack.roi_layers)
        stale = [l for l in self._selection.layers if id(l) not in current_rois]
        if stale:
            for l in stale:
                self._selection.remove(l)

    def _update_selection_highlights(self):
        """Re-render ROIs whose selection state changed.

        Boundaries are now baked into ROI overlays (cyan for selected,
        yellow for others), so this just refreshes the affected items
        instead of maintaining separate highlight overlay items.
        """
        # Clean up any legacy highlight items
        scene = self._scene
        for item in self._selection_highlight_items:
            scene.removeItem(item)
        self._selection_highlight_items.clear()

        # Determine which ROIs changed selection state or active status
        new_selected = {id(l) for l in self._selection.layers}
        old_selected = getattr(self, '_prev_selected_ids', set())
        changed = old_selected.symmetric_difference(new_selected)
        self._prev_selected_ids = new_selected

        active_rid = id(self._active_layer) if self._active_layer else None
        prev_active_rid = getattr(self, '_prev_active_rid', None)
        self._prev_active_rid = active_rid
        # Also re-render if active layer changed within the same selection
        # (old active needs LOD demotion, new active needs LOD 0)
        if active_rid != prev_active_rid:
            if prev_active_rid is not None:
                changed.add(prev_active_rid)
            if active_rid is not None:
                changed.add(active_rid)

        if not changed:
            return

        gof = self.layer_stack._global_opacity_factor
        lod = self._current_lod_level()
        # During a full refresh's event pump: replay it only if this pass
        # draws for another selection, active ROI, LOD or outline width than
        # the refresh started with (not, e.g., for a queued notification of a
        # selection made just before it).
        replay_if_drawn = (
            self._refresh_pumping
            and (new_selected, active_rid, lod, self._boundary_thickness_px())
            != self._refresh_selection_state)
        for i, roi in enumerate(self.layer_stack.roi_layers):
            rid = id(roi)
            if rid in changed:
                # Only the active layer needs LOD 0 (for dirty compositing);
                # other ROIs use viewport LOD like refresh_overlays.
                target_lod = 0 if rid == active_rid else lod
                self._refresh_roi_item(roi, i, gof, lod_level=target_lod)
                if replay_if_drawn:
                    # The running full refresh drew this ROI for another
                    # selection, active ROI, LOD or outline width: its older
                    # result may overwrite this redraw.
                    self._replay_full_refresh = True
                item = self._roi_items.get(rid)
                if item is None or not item.isVisible():
                    self._roi_lod[rid] = target_lod
                elif rid == active_rid:
                    # The active ROI is always drawn whole at full resolution,
                    # whatever the zoom or viewport: now up to date (else the
                    # next edit's flush would draw it whole again).
                    self._roi_lod[rid] = target_lod
                    self._roi_stale.discard(rid)
                    self._roi_lod_pending.discard(rid)
                elif rid in self._roi_stale:
                    # Keeps its mark: drawn again once it is in view.
                    self._roi_lod[rid] = target_lod
                else:
                    self._note_selective_lod(roi, target_lod)

    def _pulse_selection(self):
        """Animated grow-then-shrink pulse on selection for visual emphasis."""
        # Stop any running pulse
        if self._pulse_timer is not None:
            self._pulse_timer.stop()
            self._pulse_timer = None

        layer = self._active_layer
        if layer is None:
            return
        rid = id(layer)
        pop_item = self._roi_items.get(rid)
        if pop_item is None:
            return
        rect = pop_item._rect
        iw, ih = rect.width(), rect.height()
        if iw <= 0 or ih <= 0:
            return

        # Compute max grow in item-local pixels (fixed 3 screen px per side)
        item_scale = pop_item.scale() or 1.0
        zoom = self.transform().m11()
        scene_per_px = 1.0 / (zoom * item_scale) if zoom * item_scale else 1.0
        max_grow = 3.0 * scene_per_px

        cx, cy = iw / 2.0, ih / 2.0

        # 200ms ease-out-in: ramp up first half, ramp down second half
        timeline = QTimeLine(200, self)
        timeline.setFrameRange(0, 100)

        def _on_frame(frame):
            # 0→50: grow, 50→100: shrink  (triangle envelope)
            t_norm = frame / 100.0
            frac = 1.0 - abs(2.0 * t_norm - 1.0)  # 0→1→0
            grow = max_grow * frac
            sx = (iw + 2 * grow) / iw
            sy = (ih + 2 * grow) / ih
            t = QTransform(sx, 0, 0, sy, cx * (1 - sx), cy * (1 - sy))
            pop_item.setTransform(t)

        def _on_finished():
            pop_item.setTransform(QTransform())

        timeline.frameChanged.connect(_on_frame)
        timeline.finished.connect(_on_finished)
        timeline.start()
        self._pulse_timer = timeline

    # ------------------------------------------------------------------
    # Image display — single QGraphicsPixmapItem (no tile pyramid)
    # ------------------------------------------------------------------

    def set_tint_color(self, tint_color):
        """Set the display tint for the background image (None for grayscale)."""
        self._tint_color = tint_color

    def _cancel_deferred_adjustment(self):
        """Stop a pending full-image adjustment redraw (it would paint the
        old single view over whatever replaces the image)."""
        timer = getattr(self, '_full_adj_timer', None)
        if timer is not None:
            timer.stop()

    def _remove_image_item(self):
        """Remove the image (and any preview drawn on top of it) from the scene."""
        self._cancel_deferred_adjustment()
        if self._image_item:
            self._scene.removeItem(self._image_item)
            self._image_item = None
        self._image_preview_item = None  # was a child of the removed item

    def refresh_image(self):
        t0 = time.perf_counter()
        self._remove_image_item()
        self._display_cache = None  # invalidate cached uint8

        img_layer = self.layer_stack.image_layer
        if img_layer is None:
            self._empty_hint.setVisible(True)
            return

        self._empty_hint.setVisible(False)
        data = self._get_display_uint8()
        if data is None:
            return
        # Apply brightness/contrast/exposure/gamma adjustments (display-time)
        if self._adjustments is not None and not self._adjustments.is_identity():
            data = self._adjustments.apply(data)
        tint = getattr(self, '_tint_color', None)
        if tint is not None and data.ndim == 2:
            data = _apply_tint(data, tint)

        pixmap = numpy_to_qpixmap(data)
        self._image_item = QGraphicsPixmapItem(pixmap)
        self._image_item.setZValue(_IMAGE_Z)
        self._scene.addItem(self._image_item)
        # Scene rect with modest margin for comfortable panning
        h, w = img_layer.data.shape[:2]
        m = min(w, h) // 4  # 25% margin
        self._scene.setSceneRect(QRectF(-m, -m, w + 2 * m, h + 2 * m))
        self._report_render((time.perf_counter() - t0) * 1000, "refresh_image")

    def _get_display_uint8(self):
        """Get the uint8 display copy of the active image.

        2D images use core.display_modes.layer_display_uint8: scaled by the
        layer's display_range (or its own min..max; uint8 without a range is
        returned as is), cached on the layer and keyed on the data array, so
        the composite view, the adjustments panel and this view share one
        copy. Changing pixels therefore means assigning a new array to
        ``layer.data``, never writing into it. Colour (H, W, C) uint8 data
        is returned as is; other colour data is normalized once into
        self._display_cache, which refresh_image() clears.
        """
        img_layer = self.layer_stack.image_layer
        if img_layer is None:
            return None
        data = img_layer.data
        if data.ndim == 2:
            # Shared with the composite view and keyed on the data array, so
            # a channel is equally bright in both views and a doc switch or
            # Z change can never serve another image's pixels.
            from montaris.core.display_modes import layer_display_uint8
            return layer_display_uint8(img_layer)
        if data.dtype == np.uint8:
            return data
        if self._display_cache is not None:
            return self._display_cache
        # Colour data: normalize to uint8 once per image load.
        from montaris.core.display_modes import to_display_uint8
        self._display_cache = to_display_uint8(data)
        return self._display_cache

    def refresh_adjustments(self):
        """Fast path: re-apply adjustments without rebuilding scene structure.

        For large images (>4MP), applies LUT only to the visible viewport
        and displays that as a viewport-sized pixmap. The full image is
        updated on a deferred timer so panning shows correct data.
        """
        if self._image_item is None:
            return
        data = self._get_display_uint8()
        if data is None:
            return

        adj = self._adjustments
        has_adj = adj is not None and not adj.is_identity()
        tint = getattr(self, '_tint_color', None)
        has_tint = tint is not None and data.ndim == 2

        if not has_adj and not has_tint:
            self._image_item.setPixmap(numpy_to_qpixmap(data))
            return

        lut = adj._build_lut() if has_adj else None

        h, w = data.shape[:2]
        if h * w > LARGE_IMAGE_PIXELS:
            # Large image: process only visible viewport for responsive sliders
            in_view = self.visible_image_region()
            if in_view is None:
                return
            x0, y0, x1, y1 = in_view

            region = data[y0:y1, x0:x1]
            if lut is not None:
                region = lut[region]
            if has_tint and region.ndim == 2:
                region = _apply_tint(region, tint)

            pixmap = numpy_to_qpixmap(region)
            self._image_item.setPixmap(pixmap)
            self._image_item.setOffset(x0, y0)

            # Schedule deferred full-image update for when user stops adjusting
            if not hasattr(self, '_full_adj_timer'):
                self._full_adj_timer = QTimer(self)
                self._full_adj_timer.setSingleShot(True)
                self._full_adj_timer.setInterval(300)
                self._full_adj_timer.timeout.connect(self._deferred_full_adjustment)
            self._full_adj_timer.start()
        else:
            # Small image: process everything directly
            result = lut[data] if lut is not None else data
            if has_tint and result.ndim == 2:
                result = _apply_tint(result, tint)
            self._image_item.setPixmap(numpy_to_qpixmap(result))
            self._image_item.setOffset(0, 0)

    def visible_image_region(self):
        """Return (x0, y0, x1, y1) of the image part in view, or None when no
        image is loaded or none of it is in view. Same clamping as
        refresh_adjustments()."""
        img = self.layer_stack.image_layer
        if img is None:
            return None
        h, w = img.data.shape[:2]
        vr = self.mapToScene(self.viewport().rect()).boundingRect()
        x0 = max(0, int(vr.x()))
        y0 = max(0, int(vr.y()))
        x1 = min(w, int(vr.x() + vr.width()) + 1)
        y1 = min(h, int(vr.y() + vr.height()) + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        return x0, y0, x1, y1

    def view_scale(self):
        """Screen pixels per image pixel at the current zoom."""
        t = self.viewportTransform()
        return max(float(np.hypot(t.m11(), t.m12())), 1e-6)

    def show_image_preview(self, data, x0, y0, x1, y1):
        """Draw ``data`` (already adjusted) over image region (x0, y0)-(x1, y1).

        The preview may be smaller than the region (sampled at screen
        resolution); it is stretched to cover it. It sits on top of the full
        image, below the ROIs, so the full image, its bounds (Fit to Window,
        the minimap) and the parts out of view stay as they are. The next
        full redraw removes it.
        """
        if self._image_item is None or data.size == 0:
            return
        if self._image_preview_item is None:
            self._image_preview_item = QGraphicsPixmapItem(self._image_item)
            self._image_preview_item.setAcceptedMouseButtons(Qt.NoButton)
        preview = self._image_preview_item
        preview.setPixmap(numpy_to_qpixmap(data))
        h, w = data.shape[:2]
        preview.setPos(x0, y0)
        preview.setTransform(QTransform.fromScale((x1 - x0) / w, (y1 - y0) / h))

    def _deferred_full_adjustment(self):
        """Apply adjustments to the full image (called after slider stops)."""
        if self._image_item is None:
            return
        data = self._get_display_uint8()
        if data is None:
            return
        adj = self._adjustments
        if adj is not None and not adj.is_identity():
            lut = adj._build_lut()
            data = lut[data]
        tint = getattr(self, '_tint_color', None)
        if tint is not None and data.ndim == 2:
            data = _apply_tint(data, tint)
        self._image_item.setPixmap(numpy_to_qpixmap(data))
        self._image_item.setOffset(0, 0)

    def refresh_image_from_array(self, data, apply_adjustments=True):
        """Display an arbitrary numpy array as the background image.

        ``apply_adjustments=False`` when ``data`` already carries them (the
        composite applies each channel's own brightness/contrast).
        """
        self._remove_image_item()
        # Apply brightness/contrast/exposure/gamma adjustments (display-time)
        if (apply_adjustments and self._adjustments is not None
                and not self._adjustments.is_identity()):
            data = self._adjustments.apply(data)
        pixmap = numpy_to_qpixmap(data)
        self._image_item = QGraphicsPixmapItem(pixmap)
        self._image_item.setZValue(_IMAGE_Z)
        self._scene.addItem(self._image_item)
        h, w = data.shape[:2]
        m = min(w, h) // 4
        self._scene.setSceneRect(QRectF(-m, -m, w + 2 * m, h + 2 * m))

    def _image_clip_rect(self):
        """Return QRectF of image bounds for clipping ROI overlays."""
        img = self.layer_stack.image_layer
        if img is not None:
            h, w = img.data.shape[:2]
            return QRectF(0, 0, w, h)
        return None

    # ------------------------------------------------------------------
    # ROI overlay display — per-ROI _ROIOverlayItem (tight bbox)
    # ------------------------------------------------------------------

    def refresh_overlays(self):
        """Rebuild all ROI pixmap items from current mask/color state.

        Shows a progress bar for large batches and processes events
        to keep the UI responsive during rasterization.
        """
        if self._refreshing:
            # Re-entrant: a delete, opacity change, Show All, ... made while
            # this refresh pumps events. Redo it all once this one returns.
            if self._refresh_pumping:
                self._replay_full_refresh = True
            return  # prevent re-entrant calls from signal cascades
        self._refreshing = True
        self._replay_full_refresh = False
        try:
            self._do_refresh_overlays()
        finally:
            self._refreshing = False
            self._refresh_pumping = False
            self._refresh_selection_state = None
            if self._replay_full_refresh or self._deferred_roi_visibility:
                QTimer.singleShot(0, self._after_full_refresh)

    def _after_full_refresh(self):
        """After a full refresh: redo it if something changed while it pumped
        events, else redo the show/hide of ROIs toggled meanwhile."""
        if self._refreshing:
            return   # that refresh schedules this again when it returns
        if self._replay_full_refresh:
            self._replay_full_refresh = False
            self._deferred_roi_visibility.clear()   # the full refresh covers them
            self.refresh_overlays()
            return
        pending = self._deferred_roi_visibility
        self._deferred_roi_visibility = {}
        for roi in pending.values():
            if roi in self.layer_stack.roi_layers:
                self.refresh_roi_visibility(roi)

    @staticmethod
    def _roi_off_screen(roi, vp_rect):
        """True when the ROI's displayed bbox lies outside ``vp_rect``."""
        dbbox = roi.get_display_bbox()
        if dbbox is None:
            return False
        y1, y2, x1, x2 = dbbox
        return not vp_rect.intersects(QRectF(x1, y1, x2 - x1, y2 - y1))

    def _report_render(self, ms, render_type="overlay"):
        """Report a frame to the perf monitor if available."""
        win = self.window()
        if win and hasattr(win, 'perf_monitor'):
            win.perf_monitor.record_frame()
            win.perf_monitor.record_render_time(ms)
            # Update tile cache info
            img = self.layer_stack.image_layer
            if img and img._tile_pyramid:
                cache = img._tile_pyramid._cache
                win.perf_monitor.set_tile_cache_info(f"{cache.size}/{cache._max_size}")
            else:
                win.perf_monitor.set_tile_cache_info("0")
        from montaris.core.event_logger import EventLogger
        EventLogger.instance().log("render", render_type, duration_ms=ms)

    def _do_refresh_overlays(self):
        """Internal: actual rebuild of all ROI pixmap items."""
        t0 = time.perf_counter()
        # Cancel any pending partial dirty — full rebuild supersedes
        self._pending_dirty.clear()
        if self.layer_stack.image_layer is None:
            for item in self._roi_items.values():
                item.setVisible(False)
            self._roi_stale.clear()
            self._roi_lod.clear()
            self._roi_lod_pending.clear()
            return

        gof = self.layer_stack._global_opacity_factor
        rois = self.layer_stack.roi_layers
        current_ids = {id(r) for r in rois}
        n = len(rois)

        # Remove stale items (deleted ROIs)
        for rid in list(self._roi_items.keys()):
            if rid not in current_ids:
                self._scene.removeItem(self._roi_items.pop(rid))
        # Clean tracking dicts for deleted ROIs
        self._roi_stale &= current_ids
        self._roi_lod_pending.clear()  # full refresh makes pending obsolete
        for rid in list(self._roi_lod):
            if rid not in current_ids:
                del self._roi_lod[rid]

        # Viewport culling: skip off-screen ROIs
        vp_rect = self.mapToScene(self.viewport().rect()).boundingRect()
        use_culling = vp_rect.width() > 0 and vp_rect.height() > 0
        lod = self._current_lod_level() if use_culling else 0
        self._last_lod_level = lod

        # Show progress for large batches, process events to stay responsive
        show_progress = n > 5
        if show_progress:
            from PySide6.QtWidgets import QApplication

        # Collect visible ROIs and cull off-screen ones
        # Note: bbox is invalidated by mask setter / mark_dirty, not here.
        # Keeping cached bboxes avoids decompressing compressed ROI masks.
        visible_jobs = []  # (index, roi, target_lod)
        for i, roi in enumerate(rois):
            rid = id(roi)
            if not roi.visible:
                # Hidden: hide its item wherever it is (also off-screen, so it
                # cannot reappear when panned to); nothing to render.
                existing = self._roi_items.get(rid)
                if existing is not None:
                    existing.setVisible(False)
                self._roi_stale.discard(rid)
                continue
            if (use_culling and roi != self._active_layer
                    and self._roi_off_screen(roi, vp_rect)):
                self._roi_stale.add(rid)
                continue
            self._roi_stale.discard(rid)
            target_lod = 0 if roi == self._active_layer else lod
            visible_jobs.append((i, roi, target_lod))

        nv = len(visible_jobs)
        if show_progress and nv > 0:
            self._progress_bar.setRange(0, nv)
            self._progress_bar.setValue(0)
            self._progress_bar.show()

        # Parallel path: compute RGBA arrays in threads, apply on main thread.
        # Process in batches of pool_size to cap peak memory — each batch's
        # crops/RGBAs are freed before the next batch is submitted.
        _boundary_px = self._boundary_thickness_px()
        self._last_full_boundary_px = _boundary_px
        if nv > 3:
            from montaris.core.workers import get_pool, worker_count
            from montaris.core.busy import should_process_events
            pool = get_pool()
            batch_size = worker_count() * 2
            _last_pe = time.monotonic()
            job_i = 0
            # Events (user actions) can run at should_process_events below
            if show_progress:
                self._refresh_selection_state = (
                    {id(layer) for layer in self._selection.layers},
                    id(self._active_layer) if self._active_layer else None,
                    lod, _boundary_px)
            self._refresh_pumping = show_progress

            # Get perf monitor for memory sampling during render
            _perf = getattr(self.window(), 'perf_monitor', None) if self.window() else None

            for batch_start in range(0, nv, batch_size):
                batch = visible_jobs[batch_start:batch_start + batch_size]
                futures = []
                for idx, roi, target_lod in batch:
                    if not roi.visible:
                        futures.append((idx, roi, target_lod, None))
                        continue
                    bbox = roi.get_bbox()
                    if bbox is None:
                        futures.append((idx, roi, target_lod, None))
                        continue
                    fill_mode = self.layer_stack.fill_mode
                    eff_opacity = roi.opacity * gof
                    is_sel = self._selection.contains(roi)
                    # Snapshot mask crop on main thread — workers must not
                    # read the shared roi.mask while the main thread may
                    # modify it (e.g. during processEvents).
                    y1, y2, x1, x2 = bbox
                    mask_crop = roi.get_mask_crop((y1, y2, x1, x2)).copy()
                    fut = pool.submit(
                        _compute_roi_rgba_from_crop, mask_crop, roi.color,
                        eff_opacity, fill_mode, target_lod,
                        x1 + roi.offset_x, y1 + roi.offset_y,
                        _boundary_px, self.layer_stack.boundary_color,
                        is_sel, self.layer_stack.active_boundary_color,
                    )
                    futures.append((idx, roi, target_lod, fut))

                # Sample memory after submitting batch (catches peak allocation)
                if _perf is not None:
                    _perf._sample_mem()

                # Collect batch results before submitting next batch
                for idx, roi, target_lod, fut in futures:
                    rid = id(roi)
                    if rid in self._deferred_roi_visibility:
                        # Shown/hidden while this refresh pumped events: this
                        # result predates that; it is redone after the refresh.
                        if fut is not None:
                            fut.result()
                    elif fut is None:
                        existing = self._roi_items.get(rid)
                        if existing is not None:
                            existing.setVisible(False)
                        self._roi_lod[rid] = target_lod
                    else:
                        result = fut.result()
                        self._apply_roi_rgba_result(roi, idx, result)
                        self._roi_lod[rid] = target_lod
                    job_i += 1
                    if show_progress:
                        self._progress_bar.setValue(job_i)
                        _last_pe = should_process_events(_last_pe)
            # No more event pumps. Reset before the closing selection pass
            # below: its redraws are this refresh's own, not a change a user
            # made meanwhile, so they must not replay the whole refresh.
            self._refresh_pumping = False
        else:
            # Sequential path for small counts
            for job_i, (idx, roi, target_lod) in enumerate(visible_jobs):
                self._refresh_roi_item(roi, idx, gof, lod_level=target_lod)
                self._roi_lod[id(roi)] = target_lod
                if show_progress:
                    self._progress_bar.setValue(job_i + 1)

        if show_progress:
            self._progress_bar.hide()

        self._report_render((time.perf_counter() - t0) * 1000, "refresh_overlays")
        self._update_selection_highlights()

    def flash_progress(self, message=None):
        """Show a brief progress flash to indicate rasterization.

        If *message* is given, also show it in the main window statusbar.
        """
        self._progress_bar.setRange(0, 0)  # indeterminate mode
        self._progress_bar.show()
        self._progress_hide_timer.start(400)
        if message:
            win = self.window()
            if hasattr(win, 'statusbar'):
                win.statusbar.showMessage(message, 1000)

    def refresh_overlays_lut_only(self):
        """Re-render all ROI pixmaps (for color/opacity changes)."""
        self.refresh_overlays()

    def refresh_active_overlay(self, layer):
        """Re-render only the specified ROI layer's pixmap item."""
        if layer is None or not getattr(layer, 'is_roi', False):
            return
        layer.invalidate_bbox()
        layer.clear_dirty()
        try:
            index = self.layer_stack.roi_layers.index(layer)
        except ValueError:
            return
        rid = id(layer)
        self._roi_stale.discard(rid)
        # Cancel any pending partial dirty for this layer — full rebuild supersedes
        self._pending_dirty.pop(id(layer), None)
        self._refresh_roi_item(layer, index)
        self._roi_lod[rid] = 0
        self.flash_progress()
        if layer in self._selection.layers:
            self._update_selection_highlights()

    def refresh_dirty_region(self, layer, dirty_bbox):
        """Synchronously re-rasterize only ``dirty_bbox`` of ``layer`` plus the
        usual end-of-stroke bookkeeping. Replaces the full-ROI
        ``refresh_active_overlay`` for brush / eraser releases — the
        latter ran ``binary_erosion`` over the whole ROI mask, which is
        seconds on a 71 M-pixel layer even when the actual brush stroke
        only touched a few hundred pixels.

        Caller guarantees every voxel that could have changed is inside
        ``dirty_bbox`` (the brush / eraser ``_stroke_bbox`` already does
        this). The bbox cache is invalidated and the dirty flag cleared
        so downstream consumers (layer panel pixel counts, undo,
        selection highlights) see post-stroke state.

        Note on reentrancy: ``_pending_dirty.pop`` here is safe even if a
        ``_dirty_timer.timeout`` runs concurrently — ``_flush_dirty``
        snapshots and clears the dict before iterating, so a pop during
        its iteration just removes a not-yet-processed entry.
        """
        if layer is None or not getattr(layer, 'is_roi', False):
            return
        # Drop any pending throttled-flush entry; we render synchronously
        # right now and the timer queue would otherwise re-render the
        # same region on its next tick.
        self._pending_dirty.pop(id(layer), None)
        # Invalidate bbox BEFORE rendering: if the tile path declines
        # (e.g. bbox grew past the existing pixmap) the caller falls
        # through to ``_refresh_roi_item`` which reads ``roi.get_bbox()``
        # — that cache must reflect post-stroke voxels or the full
        # rebuild misses pixels the user just painted.
        layer.invalidate_bbox()
        layer.clear_dirty()
        rid = id(layer)
        was_stale = rid in self._roi_stale
        self._render_dirty_region(layer, dirty_bbox, lod_level=0)
        if (self.layer_stack.image_layer is None or not layer.visible
                or rid in self._roi_stale):
            # Not drawn now: no image, hidden (drawn whole when shown), or
            # still stale off-screen (the viewport check draws it once in view).
            return
        if not was_stale:
            # (A stale one was just drawn whole by _render_dirty_region,
            # which recorded the LOD it used.)
            self._roi_lod[rid] = 0
        if layer in self._selection.layers:
            self._update_selection_highlights()
        # Skip the progress flash on the fast path (sub-50 ms): the
        # original full-refresh callers needed user feedback for slow
        # work, but flashing for a 50 ms brush release is just visual
        # noise (fresh-eyes review L2).

    def refresh_active_overlay_partial(self, layer, dirty_bbox):
        """Throttled partial refresh: accumulate dirty region, render on timer."""
        if layer is None or not getattr(layer, 'is_roi', False):
            return
        # (A stale ROI stays stale until _render_dirty_region draws it whole.)

        dy1, dy2, dx1, dx2 = dirty_bbox
        if dy2 <= dy1 or dx2 <= dx1:
            return

        lid = id(layer)
        if lid in self._pending_dirty:
            _, old = self._pending_dirty[lid]
            oy1, oy2, ox1, ox2 = old
            self._pending_dirty[lid] = (layer, (min(oy1, dy1), max(oy2, dy2),
                                                 min(ox1, dx1), max(ox2, dx2)))
        else:
            self._pending_dirty[lid] = (layer, dirty_bbox)

        if not self._dirty_timer.isActive():
            self._dirty_timer.start()

    def _flush_dirty(self):
        """Render all accumulated dirty regions."""
        pending = self._pending_dirty
        self._pending_dirty = {}
        if not pending:
            return
        lod = self._current_lod_level()
        t0 = time.perf_counter()
        for lid, (layer, bbox) in pending.items():
            self._render_dirty_region(layer, bbox, lod_level=lod)
        self._report_render((time.perf_counter() - t0) * 1000, "flush_dirty")

    def _render_dirty_edge_tile(self, layer, dirty_bbox, lod_level,
                                fill_mode, is_selected):
        """Re-rasterize edge + fill in a small tile around ``dirty_bbox``
        and composite it onto the existing pixmap item.

        Tile geometry:

        * The painted output region is the dirty bbox **inflated by
          ``thickness``** — a voxel just outside the dirty bbox can have
          its edge state flip when its neighbour inside the dirty bbox
          changes, so the un-inflated version leaves a stale fringe of
          yellow boundary pixels just outside the brush stroke
          (fresh-eyes M2).
        * The mask is cropped with a ``2 * thickness`` pad — the
          inflated output PLUS another ``thickness`` of neighbourhood
          context so ``_compute_thick_edge`` (thin-edge scan, then every
          pixel within ``thickness - 1`` city-block distance of it) is
          correct at every output voxel (Codex HIGH #1).

        Returns True on success, False to let the caller fall back to
        the full-ROI ``_refresh_roi_item`` path. Any exception during
        QPainter / numpy work also returns False — matches the in-place
        texture upload pattern in ``view_3d.py`` so transient failures
        recover gracefully instead of crashing the stroke.
        """
        # LOD > 0 (downsampled non-active overlay) keeps using the full-
        # refresh path. We only know the active layer is forced to LOD 0;
        # for an auto-overlap recipient at a different scale, compositing
        # full-res tiles into a scaled item leaves a mis-scaled overlay.
        if lod_level > 0:
            return False

        rid = id(layer)
        existing = self._roi_items.get(rid)
        if existing is None:
            return False  # first render — let _refresh_roi_item create it
        # ``_render_dirty_region`` already declines on scaled items, but
        # belt-and-suspenders if a future caller goes around it.
        try:
            if abs(existing.scale() - 1.0) > 1e-6:
                return False
        except Exception:
            pass
        # Hidden ROI: don't make it visible again. ``_refresh_roi_item``
        # handles this case correctly; the tile path mirrors that here
        # (Codex review MEDIUM #2 — ``_render_dirty_edge_tile`` previously
        # called ``existing.setVisible(True)`` unconditionally, which
        # un-hid layers that the user toggled off).
        if not getattr(layer, 'visible', True):
            existing.setVisible(False)
            return True

        dy1, dy2, dx1, dx2 = dirty_bbox
        if dy2 <= dy1 or dx2 <= dx1:
            return False

        h, w = layer.shape
        thickness = max(1, self._boundary_thickness_px())
        # Inflate the painted output by ``thickness`` so edge pixels
        # whose state flipped because of changes inside ``dirty_bbox``
        # also get repainted (fresh-eyes review M2).
        oy1 = max(0, dy1 - thickness)
        oy2 = min(h, dy2 + thickness)
        ox1_o = max(0, dx1 - thickness)
        ox2_o = min(w, dx2 + thickness)
        # Mask context for the edge computation needs another
        # ``thickness`` of pad on top of that: ``_compute_thick_edge``
        # first detects the thin edge (1-voxel neighbourhood) then keeps
        # pixels within ``thickness - 1`` (city-block) of it, so a pixel
        # inside the output region depends on mask values up to
        # ``thickness`` voxels
        # outside it (Codex review HIGH #1 — the prior +1 pad let a
        # nearby pre-existing structure poison thick boundaries).
        py1 = max(0, oy1 - thickness)
        py2 = min(h, oy2 + thickness)
        px1 = max(0, ox1_o - thickness)
        px2 = min(w, ox2_o + thickness)
        if py2 <= py1 or px2 <= px1:
            return False

        try:
            # Partial RLE decode when compressed; full mask access is
            # avoided so brush.py's auto-overlap ``compress()`` calls
            # actually keep memory bounded (Codex review MEDIUM #1).
            mask_padded = layer.get_mask_crop((py1, py2, px1, px2))
            edge_padded = _compute_thick_edge(mask_padded, thickness)

            # Crop edge + mask to the inflated output region.
            iy1 = oy1 - py1
            iy2 = oy2 - py1
            ix1 = ox1_o - px1
            ix2 = ox2_o - px1
            edge = edge_padded[iy1:iy2, ix1:ix2]
            inner_mask = mask_padded[iy1:iy2, ix1:ix2]
            oh, ow = inner_mask.shape

            r, g, b = layer.color
            gof = self.layer_stack._global_opacity_factor
            effective_opacity = int(layer.opacity * gof)
            if is_selected:
                bc = self.layer_stack.active_boundary_color
            else:
                bc = self.layer_stack.boundary_color

            rgba = np.zeros((oh, ow, 4), dtype=np.uint8)
            if fill_mode in ('boundary', 'outline'):
                rgba[edge] = [*bc, effective_opacity]
            elif fill_mode == 'both':
                fill_alpha = max(1, effective_opacity // 2)
                painted = inner_mask > 0
                rgba[painted] = [r, g, b, fill_alpha]
                rgba[edge] = [*bc, min(255, effective_opacity)]
            else:  # solid + selected → fill plus active-color edge
                painted = inner_mask > 0
                rgba[painted] = [r, g, b, effective_opacity]
                if is_selected:
                    rgba[edge] = [*bc, min(255, effective_opacity)]

            rgba = np.ascontiguousarray(rgba)
            qimg = QImage(rgba.data, ow, oh, ow * 4, QImage.Format_RGBA8888)
            if qimg.isNull():
                return False  # Qt refused the allocation
            dirty_img = qimg.copy()  # detach from numpy buffer
            if dirty_img.isNull():
                return False

            image = existing.image()
            ox, oy = int(existing.pos().x()), int(existing.pos().y())
            pw, ph = image.width(), image.height()

            # Bbox-growth path is unsafe for tile compositing: thick
            # edges of pre-existing mask pixels can spill outside the
            # original tightly-cropped pixmap, but ``_refresh_roi_item``
            # never painted those spill pixels (it crops to the ROI
            # bbox). When the new tile sits outside the old pixmap,
            # any pixel in the gap between the old pixmap edge and the
            # new tile inherits ``alpha=0`` instead of the thick-edge
            # colour the full refresh would have produced. Decline so
            # the caller falls back to ``_refresh_roi_item`` and the
            # whole new bbox gets re-rendered correctly.
            px1_e, py1_e = ox, oy
            px2_e, py2_e = ox + pw, oy + ph
            if (ox1_o < px1_e or oy1 < py1_e
                    or ox2_o > px2_e or oy2 > py2_e):
                return False

            p = QPainter(image)
            if not p.isActive():
                return False
            p.setCompositionMode(QPainter.CompositionMode_Source)
            p.drawImage(ox1_o - ox, oy1 - oy, dirty_img)
            p.end()
            existing.updateDirty(QRectF(ox1_o - ox, oy1 - oy, ow, oh))
            existing.setVisible(True)
            self._note_outline_width(thickness)
            return True
        except Exception:
            # QImage/QPainter or numpy edge cases — let _refresh_roi_item
            # rebuild the layer from scratch so the user still sees a
            # correct overlay.
            return False

    def _render_dirty_region(self, layer, dirty_bbox, lod_level=0):
        """Bring the layer's overlay up to date after an edit in ``dirty_bbox``.

        Normally patches just that region (or its edge tile); when its item
        is drawn at a lower LOD (scaled) or the edge tile cannot be applied,
        the whole ROI is redrawn instead. With no image, or when the ROI is
        hidden, only keeps its item hidden. A stale ROI is drawn whole,
        unless it is inactive and off-screen: then it is hidden until the
        viewport check draws it.
        """
        dy1, dy2, dx1, dx2 = dirty_bbox
        dh, dw = dy2 - dy1, dx2 - dx1
        if dh <= 0 or dw <= 0:
            return

        rid = id(layer)
        existing = self._roi_items.get(rid)
        if self.layer_stack.image_layer is None or not layer.visible:
            # Hidden (or no image): keep it hidden. Showing it renders the
            # whole ROI anew.
            if existing is not None:
                existing.setVisible(False)
            return
        if rid in self._roi_stale:
            # Its item is missing or out of date (culled off-screen by a full
            # refresh, or shown while off-screen): patching it would leave the
            # rest wrong. Off-screen and inactive: hide it and let the viewport
            # check render it whole once in view. Otherwise render it whole now.
            vp_rect = self.mapToScene(self.viewport().rect()).boundingRect()
            if (layer is not self._active_layer
                    and vp_rect.width() > 0 and vp_rect.height() > 0
                    and self._roi_off_screen(layer, vp_rect)):
                if existing is not None:
                    existing.setVisible(False)
                self._schedule_viewport_lod_check()
                return
            try:
                index = self.layer_stack.roi_layers.index(layer)
            except ValueError:
                return
            # Inactive: at the viewport's LOD, as the viewport check would draw
            # it (not the dirty path's full resolution).
            target_lod = (0 if layer is self._active_layer
                          else self._current_lod_level())
            self._refresh_roi_item(layer, index, lod_level=target_lod)
            self._roi_stale.discard(rid)
            self._note_selective_lod(layer, target_lod)
            return

        # If the existing pixmap is rendered at a non-1 scale (it was
        # last refreshed at LOD > 0 in ``_refresh_roi_item``), tile-
        # compositing in full-res scene coordinates would write into the
        # downsampled image at the wrong position. Decline both branches
        # (edge-tile and solid) — fall through to a full LOD-0 rebuild
        # via ``_refresh_roi_item`` (Codex review HIGH).
        if existing is not None:
            try:
                if abs(existing.scale() - 1.0) > 1e-6:
                    try:
                        idx = self.layer_stack.roi_layers.index(layer)
                    except ValueError:
                        return
                    self._refresh_roi_item(layer, idx,
                                            lod_level=lod_level)
                    return
            except Exception:
                pass

        # Boundary / selected rendering needs the full mask context to
        # compute the edge — but only within ``2 * thickness`` pixels of
        # any changed voxel can the edge actually have flipped, so we
        # can crop a small padded tile, recompute edge there, and
        # composite. The active ROI is always selected during a stroke,
        # so the old "fall back to full refresh" path was triggered on
        # every brush move + release on the user's 71 M-pixel masks.
        fill_mode = self.layer_stack.fill_mode
        is_selected = self._selection.contains(layer)
        # During an active stroke skip the edge tile (it costs tens of
        # ms per flush at low zoom because of the thickness-wide
        # outline growth). The user sees a solid-fill update for
        # the freshly-painted region and the proper thick edge appears
        # once on release via ``refresh_dirty_region``. Without this
        # gate continuous drags stutter every few move events as the
        # 16 ms timer fires the flush mid-drag.
        needs_edge = (
            (fill_mode in ('boundary', 'outline', 'both') or is_selected)
            and not self._stroke_in_progress
        )
        if needs_edge:
            target_lod = 0 if layer is self._active_layer else lod_level
            if self._render_dirty_edge_tile(layer, dirty_bbox, target_lod,
                                             fill_mode, is_selected):
                return
            # Tile path declined (no existing item, bbox grew, etc.)
            # — fall through to full-ROI refresh.
            try:
                idx = self.layer_stack.roi_layers.index(layer)
            except ValueError:
                return
            self._refresh_roi_item(layer, idx, lod_level=target_lod)
            return

        r, g, b = layer.color
        gof = self.layer_stack._global_opacity_factor
        alpha = int(layer.opacity * gof)

        # Build RGBA tile for dirty region from actual mask data.
        # ``get_mask_crop`` does a partial RLE decode when the layer is
        # compressed instead of fully decompressing the whole 71 M-pixel
        # mask — important for auto-overlap recipients that brush.py
        # explicitly compresses to bound memory (Codex review MEDIUM #1).
        mask_crop = layer.get_mask_crop((dy1, dy2, dx1, dx2))

        # LOD downsampling during stroke for performance
        scale_factor = 1
        if lod_level > 0:
            factor = 1 << lod_level
            th = (dh // factor) * factor
            tw = (dw // factor) * factor
            if th > 0 and tw > 0:
                mask_crop = mask_crop[:th, :tw].reshape(
                    th // factor, factor, tw // factor, factor
                ).max(axis=(1, 3))
                dh, dw = th // factor, tw // factor
                scale_factor = factor

        rgba = np.zeros((dh, dw, 4), dtype=np.uint8)
        painted = mask_crop > 0
        rgba[painted] = [r, g, b, alpha]
        rgba = np.ascontiguousarray(rgba)
        qimg = QImage(rgba.data, dw, dh, dw * 4, QImage.Format_RGBA8888)
        dirty_img = qimg.copy()  # detach from numpy buffer

        # Scale back up if downsampled
        if scale_factor > 1:
            full_img = QImage(dx2 - dx1, dy2 - dy1, QImage.Format_RGBA8888)
            full_img.fill(QColor(0, 0, 0, 0))
            p = QPainter(full_img)
            target = QRectF(0, 0, full_img.width(), full_img.height())
            p.drawImage(target, dirty_img)
            p.end()
            dirty_img = full_img

        if existing is None:
            # First paint on empty ROI — create item from dirty region
            try:
                index = self.layer_stack.roi_layers.index(layer)
            except ValueError:
                return
            item = _ROIOverlayItem()
            item.setImage(dirty_img)
            item.setPos(dx1, dy1)
            item.setZValue(1 + index * 0.001)
            item.setClipRect(self._image_clip_rect())
            self._scene.addItem(item)
            self._roi_items[rid] = item
            return

        image = existing.image()
        ox, oy = int(existing.pos().x()), int(existing.pos().y())
        pw, ph = image.width(), image.height()

        # Expand image if dirty region extends beyond current bounds
        px1, py1 = ox, oy
        px2, py2 = ox + pw, oy + ph
        nx1, ny1 = min(px1, dx1), min(py1, dy1)
        nx2, ny2 = max(px2, dx2), max(py2, dy2)

        if nx1 < px1 or ny1 < py1 or nx2 > px2 or ny2 > py2:
            new_img = QImage(nx2 - nx1, ny2 - ny1, QImage.Format_RGBA8888)
            new_img.fill(QColor(0, 0, 0, 0))
            p = QPainter(new_img)
            p.drawImage(px1 - nx1, py1 - ny1, image)
            p.end()
            image = new_img
            existing.setImage(image)
            existing.setPos(nx1, ny1)
            ox, oy = nx1, ny1

        # Composite dirty tile onto image — in-place, no COW
        p = QPainter(image)
        p.setCompositionMode(QPainter.CompositionMode_Source)
        p.drawImage(dx1 - ox, dy1 - oy, dirty_img)
        p.end()
        existing.updateDirty(QRectF(dx1 - ox, dy1 - oy,
                                    dirty_img.width(), dirty_img.height()))

    def _refresh_roi_item(self, roi, index, gof=None, lod_level=0):
        """Create or update the _ROIOverlayItem for a single ROI."""
        if gof is None:
            gof = self.layer_stack._global_opacity_factor

        rid = id(roi)
        existing = self._roi_items.get(rid)

        if self.layer_stack.image_layer is None or not roi.visible:
            if existing is not None:
                existing.setVisible(False)
            return

        bbox = roi.get_bbox()  # cached
        if bbox is None:
            if existing is not None:
                existing.setVisible(False)
            return

        y1, y2, x1, x2 = bbox
        bh, bw = y2 - y1, x2 - x1
        r, g, b = roi.color
        effective_opacity = int(roi.opacity * gof)
        fill_mode = self.layer_stack.fill_mode
        is_selected = self._selection.contains(roi)

        mask_crop = roi.get_mask_crop((y1, y2, x1, x2))

        # LOD downsampling: max-pool mask then scale up in Qt
        scale_factor = 1
        if lod_level > 0:
            factor = 1 << lod_level
            th = (bh // factor) * factor
            tw = (bw // factor) * factor
            if th > 0 and tw > 0:
                mask_crop = mask_crop[:th, :tw].reshape(
                    th // factor, factor, tw // factor, factor
                ).max(axis=(1, 3))
                bh, bw = th // factor, tw // factor
                scale_factor = factor

        rgba = np.zeros((bh, bw, 4), dtype=np.uint8)
        boundary_px = self._boundary_thickness_px()
        if self._draws_outline(roi):
            self._note_outline_width(boundary_px)
        thickness = max(1, boundary_px // scale_factor)
        # Boundary color: cyan for active, yellow for all others
        if is_selected:
            bc = self.layer_stack.active_boundary_color
        else:
            bc = self.layer_stack.boundary_color

        if fill_mode in ('boundary', 'outline'):
            edge = _compute_thick_edge(mask_crop, thickness)
            rgba[edge] = [*bc, effective_opacity]
        elif fill_mode == 'both':
            fill_alpha = max(1, effective_opacity // 2)
            painted = mask_crop > 0
            rgba[painted] = [r, g, b, fill_alpha]
            edge = _compute_thick_edge(mask_crop, thickness)
            rgba[edge] = [*bc, min(255, effective_opacity)]
        else:  # solid
            painted = mask_crop > 0
            rgba[painted] = [r, g, b, effective_opacity]
            # In solid mode, active ROI still gets cyan boundary
            if is_selected:
                edge = _compute_thick_edge(mask_crop, thickness)
                rgba[edge] = [*bc, min(255, effective_opacity)]

        rgba = np.ascontiguousarray(rgba)
        qimg = QImage(rgba.data, bw, bh, bw * 4, QImage.Format_RGBA8888)

        disp_x = x1 + roi.offset_x
        disp_y = y1 + roi.offset_y
        clip = self._image_clip_rect()
        z = 1 + index * 0.001
        if existing is not None:
            existing.setImage(qimg.copy())
            existing.setPos(disp_x, disp_y)
            existing.setZValue(z)
            existing.setClipRect(clip)
            existing.setVisible(True)
        else:
            item = _ROIOverlayItem()
            item.setImage(qimg.copy())
            item.setPos(disp_x, disp_y)
            item.setZValue(z)
            item.setClipRect(clip)
            self._scene.addItem(item)
            self._roi_items[rid] = item
            existing = item

        if scale_factor > 1:
            existing.setScale(scale_factor)
        else:
            existing.setScale(1)

    def _apply_roi_rgba_result(self, roi, index, result):
        """Apply precomputed RGBA result to the scene (main thread only)."""
        rid = id(roi)
        existing = self._roi_items.get(rid)
        rgba, bw, bh, disp_x, disp_y, scale_factor = result

        qimg = QImage(rgba.data, bw, bh, bw * 4, QImage.Format_RGBA8888)

        clip = self._image_clip_rect()
        z = 1 + index * 0.001
        if existing is not None:
            existing.setImage(qimg.copy())
            existing.setPos(disp_x, disp_y)
            existing.setZValue(z)
            existing.setClipRect(clip)
            existing.setVisible(True)
        else:
            item = _ROIOverlayItem()
            item.setImage(qimg.copy())
            item.setPos(disp_x, disp_y)
            item.setZValue(z)
            item.setClipRect(clip)
            self._scene.addItem(item)
            self._roi_items[rid] = item
            existing = item

        if scale_factor > 1:
            existing.setScale(scale_factor)
        else:
            existing.setScale(1)
        # Worker results (Transform All's rebuild) can carry an outline at
        # another width than the last full refresh's.
        if self._draws_outline(roi):
            self._note_outline_width(self._boundary_thickness_px())

    # ------------------------------------------------------------------
    # Brush cursor preview
    # ------------------------------------------------------------------

    def show_brush_preview(self, cx, cy, radius):
        if self._brush_preview is None:
            self._brush_preview = QGraphicsEllipseItem()
            pen = QPen(QColor(255, 255, 255, 180), 5)
            pen.setCosmetic(True)
            self._brush_preview.setPen(pen)
            self._brush_preview.setBrush(QBrush(Qt.NoBrush))
            self._brush_preview.setZValue(2000)
            self._scene.addItem(self._brush_preview)
        # Match brush preview to active ROI color (C.6)
        if self._active_layer and hasattr(self._active_layer, 'color'):
            r, g, b = self._active_layer.color
            pen = QPen(QColor(r, g, b, 200), 5)
        else:
            pen = QPen(QColor(255, 255, 255, 180), 5)
        pen.setCosmetic(True)
        self._brush_preview.setPen(pen)
        self._brush_preview.setRect(cx - radius, cy - radius,
                                    radius * 2, radius * 2)
        self._brush_preview.setVisible(True)

    def hide_brush_preview(self):
        if self._brush_preview is not None:
            self._brush_preview.setVisible(False)

    # ------------------------------------------------------------------
    # Polygon preview
    # ------------------------------------------------------------------

    def draw_polygon_preview(self, vertices, hover_point=None):
        self.clear_polygon_preview()
        if len(vertices) < 1:
            return
        pen = QPen(QColor(255, 255, 0), 1.5)
        pen.setCosmetic(True)
        # Draw open polyline (not closed polygon) so it doesn't auto-close
        path = QPainterPath()
        path.moveTo(QPointF(vertices[0][0], vertices[0][1]))
        for x, y in vertices[1:]:
            path.lineTo(QPointF(x, y))
        if hover_point:
            path.lineTo(QPointF(hover_point[0], hover_point[1]))
        self._polygon_item = self._scene.addPath(path, pen)
        self._polygon_item.setZValue(1000)
        # Large close-marker at first vertex (appears after 2+ vertices)
        if len(vertices) >= 2:
            sx, sy = vertices[0]
            scale = self.transform().m11() or 1.0
            r = max(6, 12 / max(scale, 0.01))
            marker_pen = QPen(QColor(255, 255, 0), 1.5)
            marker_pen.setCosmetic(True)
            self._polygon_close_marker = self._scene.addEllipse(
                sx - r, sy - r, r * 2, r * 2,
                marker_pen, QBrush(QColor(255, 255, 0, 100)),
            )
            self._polygon_close_marker.setZValue(1001)

    def clear_polygon_preview(self):
        if self._polygon_item:
            self._scene.removeItem(self._polygon_item)
            self._polygon_item = None
        if self._polygon_close_marker:
            self._scene.removeItem(self._polygon_close_marker)
            self._polygon_close_marker = None

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Keep progress bar at bottom
        w = self.viewport().width()
        h = self.viewport().height()
        self._progress_bar.setGeometry(0, h - 4, w, 4)
        # Center empty-state hint
        hint_w, hint_h = 380, 140
        self._empty_hint.setGeometry(
            (w - hint_w) // 2, (h - hint_h) // 2, hint_w, hint_h
        )
        # Position all floating bars
        self._position_floating_bars()

    # ------------------------------------------------------------------
    # Floating control bars
    # ------------------------------------------------------------------

    def _make_float_btn(self, lay, icon_name, fallback, tooltip, callback,
                        checkable=False):
        """Create a themed icon button and add it to *lay*."""
        b = QPushButton()
        try:
            import qtawesome as qta
            color = '#ffffff' if _theme.is_dark() else '#111'
            b.setIcon(qta.icon(icon_name, color=color))
        except ImportError:
            b.setText(fallback)
        b.setFixedSize(26, 26)
        b.setToolTip(tooltip)
        b.setStyleSheet(_theme.zoom_bar_button_style())
        b.clicked.connect(callback)
        b._qta_name = icon_name
        if checkable:
            b.setCheckable(True)
        lay.addWidget(b)
        self._floating_btns.append(b)
        return b

    def _make_float_bar(self):
        """Return a new transparent floating bar widget."""
        bar = QWidget(self)
        bar.setObjectName("FloatingBar")
        bar.setAttribute(Qt.WA_TransparentForMouseEvents, False)
        bar.setStyleSheet(_theme.zoom_bar_style())
        return bar

    # -- Bottom-right: Zoom ------------------------------------------------

    def _build_zoom_bar(self):
        bar = self._make_float_bar()
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.setSpacing(2)

        self._zb_out = self._make_float_btn(lay, 'fa6s.minus', '-',
                                             'Zoom Out (Ctrl+-)', self.zoom_out)
        self._zb_pct = QPushButton('100%')
        self._zb_pct.setFixedHeight(26)
        self._zb_pct.setMinimumWidth(48)
        self._zb_pct.setToolTip('Reset Zoom 1:1 (Ctrl+1)')
        self._zb_pct.setStyleSheet(_theme.zoom_bar_pct_style())
        self._zb_pct.clicked.connect(self.reset_zoom)
        lay.addWidget(self._zb_pct)
        self._zb_in = self._make_float_btn(lay, 'fa6s.plus', '+',
                                            'Zoom In (Ctrl+=)', self.zoom_in)
        bar.adjustSize()
        bar.show()
        return bar

    # -- Top-left: View (below HUD) ----------------------------------------

    def _build_view_bar(self):
        bar = self._make_float_bar()
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.setSpacing(2)

        self._make_float_btn(lay, 'fa6s.left-right', '\u2194',
                             'Flip Horizontal (Ctrl+H)', self._cb_flip_h)
        self._make_float_btn(lay, 'fa6s.rotate', '\u21BB',
                             'Rotate 90\u00b0 CW (Ctrl+R)', self._cb_rotate_90)
        bar.adjustSize()
        bar.show()
        return bar

    # -- Top-right: Edit ----------------------------------------------------

    def _build_edit_bar(self):
        bar = self._make_float_bar()
        bar.hide()
        return bar

    # -- Bottom-left: Screenshot / Lock / Fullscreen ------------------------

    def _build_roi_bar(self):
        bar = self._make_float_bar()
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.setSpacing(2)

        self._make_float_btn(lay, 'fa6s.camera', '\U0001F4F7',
                             'Screenshot', self._cb_screenshot)
        self._lock_btn = self._make_float_btn(
            lay, 'fa6s.lock-open', '\U0001F513',
            'Lock / Unlock Editing', self._cb_toggle_lock, checkable=True)
        self._make_float_btn(lay, 'fa6s.maximize', '\u26F6',
                             'Fullscreen (F11)', self._cb_fullscreen)
        bar.adjustSize()
        bar.show()
        return bar

    # -- Positioning --------------------------------------------------------

    def _position_floating_bars(self):
        """Pin each bar to its corner."""
        vw = self.viewport().width()
        vh = self.viewport().height()
        margin = 10

        # Bottom-right: zoom
        bw, bh = self._zoom_bar.sizeHint().width(), self._zoom_bar.sizeHint().height()
        self._zoom_bar.move(vw - bw - margin, vh - bh - 14)

        # Top-left: view (below HUD)
        hud_bottom = self._hud_label.y() + self._hud_label.sizeHint().height() + 4
        self._view_bar.move(margin - 4, hud_bottom)

        # Top-right: edit
        ew = self._edit_bar.sizeHint().width()
        self._edit_bar.move(vw - ew - margin, margin)

        # Bottom-left: roi nav
        rh = self._roi_bar.sizeHint().height()
        self._roi_bar.move(margin - 4, vh - rh - 14)

    # -- Callbacks (delegate to parent MontarisApp) -------------------------

    def _app(self):
        """Return parent MontarisApp instance."""
        return self.window()

    def _cb_flip_h(self):
        app = self._app()
        if app and hasattr(app, 'flip_horizontal'):
            app.flip_horizontal()

    def _cb_rotate_90(self):
        app = self._app()
        if app and hasattr(app, 'rotate_90'):
            app.rotate_90()

    def _cb_toggle_lock(self):
        self._editing_locked = self._lock_btn.isChecked()
        try:
            import qtawesome as qta
            color = '#dcdcdc' if _theme.is_dark() else '#333'
            icon_name = 'fa6s.lock' if self._editing_locked else 'fa6s.lock-open'
            self._lock_btn.setIcon(qta.icon(icon_name, color=color))
            self._lock_btn._qta_name = icon_name
        except ImportError:
            self._lock_btn.setText('\U0001F512' if self._editing_locked else '\U0001F513')

    def _cb_screenshot(self):
        """Save a screenshot of the current canvas view."""
        app = self._app()
        if not app:
            return
        from PySide6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getSaveFileName(
            app, "Save Screenshot", "",
            "PNG (*.png);;JPEG (*.jpg);;All Files (*)",
        )
        if path:
            pixmap = self.grab()
            pixmap.save(path)
            if hasattr(app, 'toast'):
                app.toast.show(f"Screenshot saved", "success")

    def _cb_fullscreen(self):
        app = self._app()
        if not app:
            return
        if app.isFullScreen():
            app.showNormal()
        else:
            app.showFullScreen()

    # -- Zoom helpers -------------------------------------------------------

    _ZOOM_MIN = 0.02   # 2%
    _ZOOM_MAX = 64.0   # 6400%

    def _clamp_scale(self, factor):
        """Apply scale factor only if the result stays within zoom limits.

        Returns True if the scale was applied, False if clamped out.
        """
        current = abs(self.transform().m11())
        target = current * factor
        if target > self._ZOOM_MAX:
            factor = self._ZOOM_MAX / current
        elif target < self._ZOOM_MIN:
            factor = self._ZOOM_MIN / current
        if abs(factor - 1.0) < 1e-6:
            return False
        self.scale(factor, factor)
        return True

    def _update_zoom_pct(self):
        """Sync zoom percentage label to current view transform."""
        zoom = self.transform().m11()
        self._zb_pct.setText(f'{zoom:.0%}')

    def fit_to_window(self):
        if self._image_item:
            self.fitInView(self._image_item, Qt.KeepAspectRatio)
        self._update_zoom_pct()

    def reset_zoom(self):
        self.resetTransform()
        self._update_zoom_pct()

    def zoom_in(self):
        if self._clamp_scale(1.25):
            self.viewport_changed.emit()
            self._update_zoom_pct()

    def zoom_out(self):
        if self._clamp_scale(1 / 1.25):
            self.viewport_changed.emit()
            self._update_zoom_pct()

    # ------------------------------------------------------------------
    # LOD / viewport culling
    # ------------------------------------------------------------------

    def _note_selective_lod(self, roi, lod):
        """Record that ``roi`` was just drawn whole at ``lod`` outside a full
        refresh or the viewport check. An inactive ROI drawn at a zoom the
        viewport check has not settled on yet is queued for it, so a quick
        zoom back is not left at this LOD. (If the zoom settles on ``lod``
        after all, the check draws it once more: harmless.)"""
        rid = id(roi)
        self._roi_lod[rid] = lod
        if roi is not self._active_layer and lod != self._last_lod_level:
            self._roi_lod_pending.add(rid)
        else:
            self._roi_lod_pending.discard(rid)

    def _draws_outline(self, roi):
        """True when ``roi``'s overlay includes an outline."""
        return (self.layer_stack.fill_mode != 'solid'
                or self._selection.contains(roi))

    def _note_outline_width(self, px):
        """An outline was just drawn ``px`` wide. If that is not the last full
        refresh's width, the next show of an outlined ROI re-renders all."""
        if px != self._last_full_boundary_px:
            self._last_full_boundary_px = None

    def _boundary_thickness_px(self):
        """Outline width in image pixels at the current zoom."""
        zoom = max(0.01, abs(self.transform().m11()))
        base = self.layer_stack.boundary_thickness
        return max(1, int(round(base / zoom)))

    def _current_lod_level(self):
        """LOD level from zoom: 0=full, 1=half, 2=quarter, 3=eighth."""
        m = abs(self.transform().m11())
        if m >= 0.5:
            return 0
        if m >= 0.25:
            return 1
        if m >= 0.125:
            return 2
        return 3

    def _schedule_viewport_lod_check(self):
        """Debounced check for stale ROIs entering viewport or LOD change."""
        if self._lod_timer is None:
            self._lod_timer = QTimer(self)
            self._lod_timer.setSingleShot(True)
            self._lod_timer.timeout.connect(self._on_viewport_changed_lod)
        # 250ms debounce — avoids re-rasterization during continuous zoom/scroll
        self._lod_timer.start(250)

    _LOD_BATCH_SIZE = 6

    def _on_viewport_changed_lod(self):
        """Rasterize stale/pending ROIs in small batches to avoid UI hitches."""
        if self.layer_stack.image_layer is None:
            return   # no image: no overlays are drawn
        if self._refreshing:
            # A full refresh is pumping events: its later results (at the LOD
            # it started with) would overwrite these redraws. Check again
            # once it has returned; _last_lod_level is left as it set it.
            self._schedule_viewport_lod_check()
            return
        # Skip LOD updates while a tool is actively dragging (transform/move preview)
        tool = self._tool
        if tool and (getattr(tool, '_dragging', False) or getattr(tool, '_moving', False)):
            return

        lod = self._current_lod_level()
        lod_changed = lod != self._last_lod_level
        self._last_lod_level = lod

        if not self._roi_stale and not lod_changed and not self._roi_lod_pending:
            return

        vp_rect = self.mapToScene(self.viewport().rect()).boundingRect()
        if vp_rect.width() <= 0 or vp_rect.height() <= 0:
            return

        gof = self.layer_stack._global_opacity_factor
        rois = self.layer_stack.roi_layers

        # On LOD change, queue visible ROIs at wrong LOD for update
        if lod_changed:
            for roi in rois:
                if not roi.visible:
                    continue   # drawn when shown (refresh_roi_visibility)
                rid = id(roi)
                target_lod = 0 if roi == self._active_layer else lod
                if self._roi_lod.get(rid) != target_lod and rid not in self._roi_stale:
                    self._roi_lod_pending.add(rid)

        # Show progress flash during LOD re-render
        self.flash_progress()

        # Process stale entries + LOD pending in a single batched pass
        budget = self._LOD_BATCH_SIZE
        needs_more = False

        for i, roi in enumerate(rois):
            rid = id(roi)
            if not roi.visible:
                # Hidden: nothing to draw, and no batch budget spent on it.
                existing = self._roi_items.get(rid)
                if existing is not None:
                    existing.setVisible(False)
                self._roi_stale.discard(rid)
                self._roi_lod_pending.discard(rid)
                continue
            target_lod = 0 if roi == self._active_layer else lod

            is_stale = rid in self._roi_stale
            is_pending = rid in self._roi_lod_pending

            if not is_stale and not is_pending:
                continue

            # Stale items need a viewport check first
            if is_stale:
                dbbox = roi.get_display_bbox()
                if dbbox is None:
                    # Emptied while stale: drop its old pixels too.
                    existing = self._roi_items.get(rid)
                    if existing is not None:
                        existing.setVisible(False)
                    self._roi_stale.discard(rid)
                    continue
                y1, y2, x1, x2 = dbbox
                if not vp_rect.intersects(QRectF(x1, y1, x2 - x1, y2 - y1)):
                    continue  # off-screen, stays in _roi_stale

            if budget <= 0:
                needs_more = True
                continue

            # Rasterize
            self._roi_stale.discard(rid)
            self._roi_lod_pending.discard(rid)
            self._refresh_roi_item(roi, i, gof, lod_level=target_lod)
            self._roi_lod[rid] = target_lod
            budget -= 1

        # Schedule next batch if work remains
        if needs_more:
            self._lod_timer.start(16)

    # ------------------------------------------------------------------
    # Event overrides
    # ------------------------------------------------------------------

    def wheelEvent(self, event):
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        if self._clamp_scale(factor):
            self.viewport_changed.emit()
            self._update_zoom_pct()

    def scrollContentsBy(self, dx, dy):
        super().scrollContentsBy(dx, dy)
        self.viewport_changed.emit()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Space:
            self._space_held = True
            self.setCursor(Qt.OpenHandCursor)
            return

        handled = False
        if self._tool:
            handled = self._tool.on_key_press(event.key(), self) or False

        # Escape: clear selection (only if tool didn't consume the event)
        if event.key() == Qt.Key_Escape and not handled:
            self._selection.clear()
            return

        if event.key() == Qt.Key_BracketLeft:
            self._adjust_brush_size(-2)
        elif event.key() == Qt.Key_BracketRight:
            self._adjust_brush_size(2)

        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key_Space:
            self._space_held = False
            self._update_cursor()
            return
        super().keyReleaseEvent(event)

    def mousePressEvent(self, event):
        if (event.button() in (Qt.MiddleButton, Qt.RightButton)
                or (self._space_held and event.button() == Qt.LeftButton)
                or (self._tool and getattr(self._tool, 'is_hand', False)
                    and event.button() == Qt.LeftButton)):
            self._is_panning = True
            self._last_pan_pos = event.position()
            self.setCursor(Qt.ClosedHandCursor)
            return

        # Ctrl+click: toggle ROI selection (empty space clears)
        if (event.button() == Qt.LeftButton
                and event.modifiers() & Qt.ControlModifier):
            scene_pos = self.mapToScene(event.position().toPoint())
            hit = SelectionModel.hit_test(
                scene_pos.x(), scene_pos.y(), self.layer_stack.roi_layers
            )
            if hit is not None:
                self._selection.toggle(hit)
            else:
                self._selection.clear()
            return

        if self._tool and event.button() == Qt.LeftButton:
            # Block drawing tools when editing is locked
            if (self._editing_locked
                    and getattr(self._tool, 'name', None) in self._PAINT_TOOLS):
                return
            # Block paint tools when no ROI is selected
            if (self._active_layer is None
                    and getattr(self._tool, 'name', None) in self._PAINT_TOOLS
                    and self.layer_stack.image_layer is not None):
                win = self.window()
                if hasattr(win, 'toast'):
                    win.toast.show(
                        "No ROI selected — create or select an ROI in Layers & Properties",
                        "warning",
                    )
                return
            scene_pos = self.mapToScene(event.position().toPoint())
            self._tool.on_press(scene_pos, self._active_layer, self)
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        scene_pos = self.mapToScene(event.position().toPoint())
        self._last_scene_pos = scene_pos
        ix, iy = int(scene_pos.x()), int(scene_pos.y())
        img = self.layer_stack.image_layer
        if img and 0 <= ix < img.data.shape[1] and 0 <= iy < img.data.shape[0]:
            val = img.data[iy, ix]
            self.cursor_moved.emit(ix, iy, str(val))
        # Update HUD (E.23, E.24)
        zoom = self.transform().m11()
        ds = getattr(self.window(), '_downsample_factor', 1) if self.window() else 1
        hud_text = f"I: ({ix}, {iy})  Z: {zoom:.0%}"
        if ds > 1:
            hud_text += f"  DS: {ds}x"
        self._hud_label.setText(hud_text)
        self._hud_label.adjustSize()

        self._update_brush_cursor(scene_pos)

        if self._is_panning:
            delta = event.position() - self._last_pan_pos
            self._last_pan_pos = event.position()
            hs = self.horizontalScrollBar()
            vs = self.verticalScrollBar()
            hs.setValue(hs.value() - int(delta.x()))
            vs.setValue(vs.value() - int(delta.y()))
            return

        if self._tool and event.buttons() & Qt.LeftButton:
            self._tool.on_move(scene_pos, self._active_layer, self)
            return

        if self._tool and not (event.buttons() & Qt.LeftButton):
            self._tool.on_move(scene_pos, self._active_layer, self)

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._is_panning and event.button() in (
            Qt.MiddleButton, Qt.RightButton, Qt.LeftButton
        ):
            self._is_panning = False
            self._update_cursor()
            return

        if self._tool and event.button() == Qt.LeftButton:
            scene_pos = self.mapToScene(event.position().toPoint())
            self._tool.on_release(scene_pos, self._active_layer, self)
            return

        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self._tool and event.button() == Qt.LeftButton:
            if hasattr(self._tool, 'finish'):
                self._tool.finish()
            return
        super().mouseDoubleClickEvent(event)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_brush_cursor(self, scene_pos):
        # Stamp tool: show rect preview (C.20)
        if (self._tool and hasattr(self._tool, 'width')
                and hasattr(self._tool, 'height') and not self._is_panning):
            sw, sh = self._tool.width, self._tool.height
            self._show_stamp_preview(scene_pos.x(), scene_pos.y(), sw, sh)
            self.hide_brush_preview()
            return

        # Hide stamp preview if not stamp tool
        self._hide_stamp_preview()

        if self._tool and hasattr(self._tool, 'size') and not self._is_panning:
            zoom = self.transform().m11() or 1.0
            radius = self._tool.size / max(zoom, 0.01) / 2
            self.show_brush_preview(scene_pos.x(), scene_pos.y(), radius)
        else:
            self.hide_brush_preview()

    def _show_stamp_preview(self, cx, cy, w, h):
        from PySide6.QtWidgets import QGraphicsRectItem
        if self._stamp_preview is None:
            self._stamp_preview = QGraphicsRectItem()
            pen = QPen(QColor(255, 255, 255, 180), 1)
            pen.setCosmetic(True)
            self._stamp_preview.setPen(pen)
            self._stamp_preview.setBrush(QBrush(Qt.NoBrush))
            self._stamp_preview.setZValue(2000)
            self._scene.addItem(self._stamp_preview)
        self._stamp_preview.setRect(cx - w / 2, cy - h / 2, w, h)
        self._stamp_preview.setVisible(True)

    def _hide_stamp_preview(self):
        if self._stamp_preview is not None:
            self._stamp_preview.setVisible(False)

    def _update_cursor(self):
        if self._space_held:
            self.setCursor(Qt.OpenHandCursor)
        elif self._tool:
            if getattr(self._tool, 'is_hand', False):
                self.setCursor(self._tool.cursor())
            elif hasattr(self._tool, 'size'):
                self.setCursor(Qt.BlankCursor)
            else:
                self.setCursor(self._tool.cursor())
        else:
            self.setCursor(Qt.CrossCursor)

    def _adjust_brush_size(self, delta):
        main_win = self.window()
        if main_win and hasattr(main_win, 'tool_panel'):
            slider = main_win.tool_panel.size_slider
            current = slider.value()
            # Adaptive step: fine at low sizes, coarser at high sizes.
            # Tier boundaries: [20, 100, 500] with steps [1, 2, 5, 10].
            # Stepping up snaps to the next boundary when crossing it.
            # Stepping down from a boundary uses the lower tier's step.
            _BOUNDS = (20, 100, 500)
            _STEPS = (1, 2, 5, 10)

            def _tier(v):
                for i, b in enumerate(_BOUNDS):
                    if v < b:
                        return i
                return len(_BOUNDS)

            if delta > 0:
                tier = _tier(current)
                new_val = current + _STEPS[tier]
                # Snap to boundary if we crossed one
                if tier < len(_BOUNDS) and current < _BOUNDS[tier] < new_val:
                    new_val = _BOUNDS[tier]
            else:
                tier = _tier(current)
                # At a boundary, use the lower tier's step
                if tier > 0 and current == _BOUNDS[tier - 1]:
                    new_val = current - _STEPS[tier - 1]
                else:
                    new_val = current - _STEPS[tier]
                # Snap to boundary if we crossed one
                if tier > 0 and new_val < _BOUNDS[tier - 1] < current:
                    new_val = _BOUNDS[tier - 1]
            slider.setValue(max(1, min(2000, new_val)))

    def refresh_brush_cursor(self):
        """Redraw the brush cursor at the last known mouse position."""
        if self._last_scene_pos is not None:
            self._update_brush_cursor(self._last_scene_pos)


# ------------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------------

def numpy_to_qimage(array):
    """QImage owning a copy of ``array``'s pixels (uint8, or scaled to it)."""
    img, _buf = _qimage_view(array)
    return img.copy()


def numpy_to_qpixmap(array):
    """QPixmap of ``array``, without numpy_to_qimage's extra full copy.

    On the window systems in _PIXMAP_CONVERTS_ON (xcb only on a 24/32-bit
    screen), QPixmap.fromImage converts these formats (Grayscale8, RGB888,
    RGBA8888) to the pixmap's own 32-bit format, writing new pixels, so the
    QImage can wrap the array's memory for the duration of the call.
    Elsewhere the image is copied first, as before.
    """
    img, buf = _qimage_view(array)
    platform = QGuiApplication.platformName()
    screen = QGuiApplication.primaryScreen() if platform == "xcb" else None
    if (platform not in _PIXMAP_CONVERTS_ON
            or (screen is not None and screen.depth() < 24)):
        img = img.copy()   # the pixmap might keep the wrapped buffer
    pixmap = QPixmap.fromImage(img)
    del img, buf
    return pixmap


def _qimage_view(array):
    """Return (QImage over the pixels, the uint8 buffer it uses).

    The QImage does not own its pixels: keep the buffer alive while the
    image is in use, or copy the image.
    """
    if array.ndim == 2:
        h, w = array.shape
        if array.dtype != np.uint8:
            mn, mx = float(array.min()), float(array.max())
            if mx > mn:
                arr = ((array.astype(np.float32) - mn) / (mx - mn) * 255).astype(np.uint8)
            else:
                arr = np.zeros_like(array, dtype=np.uint8)
        else:
            arr = np.ascontiguousarray(array)
        img = QImage(arr.data, w, h, w, QImage.Format_Grayscale8)
        return img, arr

    elif array.ndim == 3:
        h, w, c = array.shape
        if array.dtype != np.uint8:
            mn, mx = float(array.min()), float(array.max())
            if mx > mn:
                arr = ((array.astype(np.float32) - mn) / (mx - mn) * 255).astype(np.uint8)
            else:
                arr = np.zeros((h, w, c), dtype=np.uint8)
        else:
            arr = np.ascontiguousarray(array)

        if c == 1:
            arr = np.ascontiguousarray(arr[:, :, 0])
            img = QImage(arr.data, w, h, w, QImage.Format_Grayscale8)
            return img, arr

        arr = np.ascontiguousarray(arr)
        if c == 3:
            img = QImage(arr.data, w, h, w * 3, QImage.Format_RGB888)
            return img, arr
        elif c == 4:
            img = QImage(arr.data, w, h, w * 4, QImage.Format_RGBA8888)
            return img, arr

    raise ValueError(f"Unsupported array shape: {array.shape}")


def _apply_tint(array, tint_color):
    """Apply an (R, G, B) tint to a 2D grayscale array, returning an (H, W, 3) uint8 array."""
    if array.dtype != np.uint8:
        mn, mx = float(array.min()), float(array.max())
        if mx > mn:
            gray = ((array.astype(np.float32) - mn) / (mx - mn) * 255).astype(np.uint8)
        else:
            gray = np.zeros_like(array, dtype=np.uint8)
    else:
        gray = array
    # 256-entry colour table: one lookup instead of three full uint16 passes,
    # giving the same v * c // 255 values.
    table = (np.arange(256, dtype=np.uint16)[:, None]
             * np.asarray(tint_color, dtype=np.uint16)[None, :] // 255).astype(np.uint8)
    return table[gray]


def _compute_edge(mask):
    """Return boolean edge array for mask > 0 pixels."""
    try:
        from montaris.core.accel import compute_edge
        return compute_edge(mask)
    except ImportError:
        pass
    from scipy.ndimage import binary_erosion
    filled = mask > 0
    return filled ^ binary_erosion(filled)


def _compute_thick_edge(mask, thickness=1):
    """Return a boolean outline: every pixel within city-block distance
    ``thickness - 1`` of the ROI's thin edge.

    Pads the mask so the outward growth isn't clipped at the bbox boundary.
    """
    if thickness <= 1:
        thin = _compute_edge(mask)
        return thin
    from scipy.ndimage import (binary_dilation, distance_transform_cdt,
                               generate_binary_structure)
    # Pad so the outward growth has room at bbox edges
    pad = thickness
    padded = np.pad(mask, pad, mode='constant', constant_values=0)
    thin = _compute_edge(padded)
    # Grow the thin edge by ``thickness - 1`` px with the cross kernel, i.e.
    # keep every pixel within that city-block distance of the edge. (The
    # thin edge lies inside the ROI, so this never reaches further from the
    # ROI than the same distance: no separate "near the ROI" mask needed.)
    k = thickness - 1
    if not thin.any():
        thick = thin
    elif k <= 2:
        thick = binary_dilation(thin, structure=generate_binary_structure(2, 1),
                                iterations=k)
    else:
        # One distance-transform pass instead of k dilation passes over the
        # whole ROI box (k is ~10 when zoomed out on a large section). Done in
        # blocks with a k-pixel halo: a pixel within distance k of an edge
        # pixel has it within k rows and k columns, i.e. inside its block's
        # halo, so each block's result is exact. Blocks bound the scratch
        # memory (scipy builds int64 then int32 distances: ~15 B/px).
        thick = np.zeros_like(thin)
        height, width = thin.shape
        block = _THICK_EDGE_BLOCK
        for top in range(0, height, block):
            bottom = min(height, top + block)
            h_top, h_bottom = max(0, top - k), min(height, bottom + k)
            for left in range(0, width, block):
                right = min(width, left + block)
                h_left, h_right = max(0, left - k), min(width, right + k)
                tile = thin[h_top:h_bottom, h_left:h_right]
                if not tile.any():
                    continue
                dist = distance_transform_cdt(~tile, metric='taxicab')
                thick[top:bottom, left:right] = dist[
                    top - h_top:bottom - h_top,
                    left - h_left:right - h_left] <= k
    # Crop back to original dimensions
    return thick[pad:-pad, pad:-pad]


def _compute_roi_rgba_from_crop(mask_crop, color, opacity, fill_mode, lod_level,
                                disp_x, disp_y, boundary_thickness=1,
                                boundary_color=(255, 255, 0), is_selected=False,
                                active_boundary_color=(0, 255, 255)):
    """Pure numpy/scipy computation of ROI RGBA from a pre-cropped mask.

    Thread-safe: operates only on the owned mask_crop copy.
    Returns (rgba_array, width, height, disp_x, disp_y, scale_factor).
    """
    # Use Numba accel for plain solid fill (no boundary rendering needed)
    if fill_mode == 'solid' and not is_selected:
        try:
            from montaris.core.accel import compute_roi_rgba
            return compute_roi_rgba(mask_crop, color, opacity, fill_mode,
                                    lod_level, disp_x, disp_y)
        except ImportError:
            pass

    bh, bw = mask_crop.shape
    r, g, b = color
    effective_opacity = int(opacity)
    bc = active_boundary_color if is_selected else boundary_color

    scale_factor = 1
    if lod_level > 0:
        factor = 1 << lod_level
        th = (bh // factor) * factor
        tw = (bw // factor) * factor
        if th > 0 and tw > 0:
            mask_crop = mask_crop[:th, :tw].reshape(
                th // factor, factor, tw // factor, factor
            ).max(axis=(1, 3))
            bh, bw = th // factor, tw // factor
            scale_factor = factor

    # Scale boundary thickness down for LOD-downsampled mask
    bt = max(1, boundary_thickness // scale_factor) if scale_factor > 1 else boundary_thickness
    rgba = np.zeros((bh, bw, 4), dtype=np.uint8)

    if fill_mode in ('boundary', 'outline'):
        edge = _compute_thick_edge(mask_crop, bt)
        rgba[edge] = [*bc, effective_opacity]
    elif fill_mode == 'both':
        fill_alpha = max(1, effective_opacity // 2)
        painted = mask_crop > 0
        rgba[painted] = [r, g, b, fill_alpha]
        edge = _compute_thick_edge(mask_crop, bt)
        rgba[edge] = [*bc, min(255, effective_opacity)]
    else:  # solid
        painted = mask_crop > 0
        rgba[painted] = [r, g, b, effective_opacity]
        if is_selected:
            edge = _compute_thick_edge(mask_crop, bt)
            rgba[edge] = [*bc, min(255, effective_opacity)]

    rgba = np.ascontiguousarray(rgba)
    return (rgba, bw, bh, disp_x, disp_y, scale_factor)


def _composite_roi(combined, mask, color, opacity, fill_mode="solid"):
    """Composite a single ROI onto the combined RGBA array (in-place).

    Later ROIs paint over earlier ones where they have pixels.
    """
    r, g, b = color
    painted = mask > 0
    if not np.any(painted):
        return

    if fill_mode in ("outline", "boundary"):
        edge = _compute_edge(mask)
        combined[edge] = [r, g, b, opacity]
    elif fill_mode == "both":
        fill_alpha = max(1, opacity // 2)
        combined[painted] = [r, g, b, fill_alpha]
        edge = _compute_edge(mask)
        combined[edge] = [r, g, b, min(255, opacity)]
    else:
        combined[painted] = [r, g, b, opacity]


def _composite_roi_region(region, mask, color, opacity, fill_mode,
                          x1, y1, x2, y2):
    """Composite a single ROI onto a sub-region of the combined array."""
    r, g, b = color
    mask_region = mask[y1:y2, x1:x2]
    painted = mask_region > 0
    if not np.any(painted):
        return

    if fill_mode in ("outline", "boundary"):
        edge = _compute_edge(mask_region)
        region[edge] = [r, g, b, opacity]
    elif fill_mode == "both":
        fill_alpha = max(1, opacity // 2)
        region[painted] = [r, g, b, fill_alpha]
        edge = _compute_edge(mask_region)
        region[edge] = [r, g, b, min(255, opacity)]
    else:
        region[painted] = [r, g, b, opacity]


def _mask_to_rgba(mask, color, opacity=128, fill_mode="solid"):
    """Return an RGBA numpy array for the given mask and color."""
    h, w = mask.shape
    overlay = np.zeros((h, w, 4), dtype=np.uint8)
    _composite_roi(overlay, mask, color, opacity, fill_mode)
    return np.ascontiguousarray(overlay)


def mask_to_qimage(mask, color, opacity=128):
    h, w = mask.shape
    overlay = np.zeros((h, w, 4), dtype=np.uint8)
    r, g, b = color
    overlay[mask > 0] = [r, g, b, opacity]
    img = QImage(overlay.data, w, h, w * 4, QImage.Format_RGBA8888)
    return img.copy()


def mask_to_outline_qimage(mask, color, opacity=128):
    h, w = mask.shape
    filled = mask > 0
    edge = np.zeros_like(filled)
    edge[0, :] |= filled[0, :]
    edge[1:, :] |= filled[1:, :] & ~filled[:-1, :]
    edge[-1, :] |= filled[-1, :]
    edge[:-1, :] |= filled[:-1, :] & ~filled[1:, :]
    edge[:, 0] |= filled[:, 0]
    edge[:, 1:] |= filled[:, 1:] & ~filled[:, :-1]
    edge[:, -1] |= filled[:, -1]
    edge[:, :-1] |= filled[:, :-1] & ~filled[:, 1:]
    overlay = np.zeros((h, w, 4), dtype=np.uint8)
    r, g, b = color
    overlay[edge] = [r, g, b, opacity]
    img = QImage(overlay.data, w, h, w * 4, QImage.Format_RGBA8888)
    return img.copy()
