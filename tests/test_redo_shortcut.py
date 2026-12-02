"""Keyboard redo: Ctrl+Shift+Z and Ctrl+Y both redo, on every platform.
Until 2.3.1 Ctrl+Shift+Z was bound twice on Linux (the Redo menu item took
the platform's Ctrl+Shift+Z, and an extra shortcut did too), so Qt ran
neither ("Ambiguous shortcut overload"), and Ctrl+Y was not bound though
Help listed it."""
import collections

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication


def _window_level_bindings(app):
    owners = collections.defaultdict(list)
    for a in app.findChildren(QAction):
        if a.shortcutContext() in (Qt.WindowShortcut, Qt.ApplicationShortcut):
            for k in a.shortcuts():
                if not k.isEmpty():
                    owners[k.toString()].append(a.text())
    for s in app.findChildren(QShortcut):
        if s.context() in (Qt.WindowShortcut, Qt.ApplicationShortcut) and not s.key().isEmpty():
            owners[s.key().toString()].append("QShortcut")
    return owners


def test_no_key_is_bound_twice_in_the_main_window(app):
    twice = {k: v for k, v in _window_level_bindings(app).items() if len(v) > 1}
    assert twice == {}


def test_redo_answers_to_both_keys_whatever_the_platform(app):
    owners = _window_level_bindings(app)
    assert owners["Ctrl+Shift+Z"] == ["&Redo"]
    assert owners["Ctrl+Y"] == ["&Redo"]


def test_ctrl_shift_z_and_ctrl_y_redo_from_the_keyboard(app_with_image):
    app = app_with_image
    app.raise_()
    app.activateWindow()
    # window shortcuts need the active window (a window manager activates it
    # a moment later; offscreen it is at once)
    assert QTest.qWaitForWindowActive(app, 3000)
    app.canvas.setFocus()
    QApplication.processEvents()
    n = len(app.layer_stack.roi_layers)
    app.layer_panel.add_btn.click()
    QApplication.processEvents()
    assert len(app.layer_stack.roi_layers) == n + 1
    for redo_key in (QKeySequence("Ctrl+Shift+Z"), QKeySequence("Ctrl+Y")):
        QTest.keySequence(app.canvas, QKeySequence("Ctrl+Z"))
        QApplication.processEvents()
        assert len(app.layer_stack.roi_layers) == n
        QTest.keySequence(app.canvas, redo_key)
        QApplication.processEvents()
        assert len(app.layer_stack.roi_layers) == n + 1, redo_key.toString()
