"""Extended tests for montaris.widgets.debug_console.DebugConsole."""

import os
os.environ["QT_QPA_PLATFORM"] = "offscreen"

import sys
import logging
import pytest
from unittest.mock import MagicMock, patch

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QEvent
from PySide6.QtGui import QCloseEvent

# Ensure QApplication exists
_qapp = QApplication.instance() or QApplication(sys.argv)

from montaris.widgets.debug_console import DebugConsole, QtLogHandler


class TestOnEvalValid:
    """_on_eval() with a valid expression should show the result."""

    def test_eval_simple_expression(self):
        console = DebugConsole(app=None)
        console.eval_input.setText("2 + 3")
        console._on_eval()

        output = console.log_output.toPlainText()
        assert ">>> 2 + 3" in output
        assert "5" in output

    def test_eval_string_expression(self):
        console = DebugConsole(app=None)
        console.eval_input.setText("'hello'.upper()")
        console._on_eval()

        output = console.log_output.toPlainText()
        assert "HELLO" in output

    def test_eval_none_result_no_extra_output(self):
        """When eval returns None, no extra result line should appear."""
        console = DebugConsole(app=None)
        console.eval_input.setText("None")
        console._on_eval()

        output = console.log_output.toPlainText()
        lines = [l for l in output.strip().split("\n") if l.strip()]
        # Should only have the ">>> None" line, no result line
        assert len(lines) == 1
        assert ">>> None" in lines[0]

    def test_eval_clears_input(self):
        console = DebugConsole(app=None)
        console.eval_input.setText("1+1")
        console._on_eval()
        assert console.eval_input.text() == ""

    def test_eval_empty_input_ignored(self):
        console = DebugConsole(app=None)
        console.eval_input.setText("   ")
        console._on_eval()
        assert console.log_output.toPlainText() == ""


class TestOnEvalException:
    """_on_eval() with an invalid expression should show the error."""

    def test_eval_syntax_error(self):
        console = DebugConsole(app=None)
        console.eval_input.setText("1 / 0")
        console._on_eval()

        output = console.log_output.toPlainText()
        assert "Error:" in output
        assert "division by zero" in output

    def test_eval_name_error(self):
        console = DebugConsole(app=None)
        console.eval_input.setText("undefined_var")
        console._on_eval()

        output = console.log_output.toPlainText()
        assert "Error:" in output


class TestOnEvalWithApp:
    """_on_eval() with an app context provides canvas/layers in scope."""

    def test_eval_app_context(self):
        mock_app = MagicMock()
        mock_app.canvas = "canvas_mock"
        mock_app.layer_stack = "layers_mock"
        console = DebugConsole(app=mock_app)

        console.eval_input.setText("type(canvas).__name__")
        console._on_eval()

        output = console.log_output.toPlainText()
        assert "str" in output


class TestExportDiagnostics:
    """_export_diagnostics() delegates to app._export_diagnostics."""

    def test_export_delegates_to_app(self):
        mock_app = MagicMock()
        console = DebugConsole(app=mock_app)
        console._export_diagnostics()
        mock_app._export_diagnostics.assert_called_once()

    def test_export_no_app(self):
        """No crash when app is None."""
        console = DebugConsole(app=None)
        console._export_diagnostics()  # Should not raise

    def test_export_app_without_method(self):
        """No crash when app lacks _export_diagnostics."""
        mock_app = MagicMock(spec=[])
        console = DebugConsole(app=mock_app)
        console._export_diagnostics()  # Should not raise


class TestCloseEvent:
    """closeEvent() should remove the logging handler."""

    def test_close_removes_handler(self):
        console = DebugConsole(app=None)
        handler = console._handler
        root_logger = logging.getLogger()

        assert handler in root_logger.handlers

        event = QCloseEvent()
        console.closeEvent(event)

        assert handler not in root_logger.handlers

        # Re-add a no-op check: the console's widget may be deleted after
        # this test, so we must ensure the handler is gone from root logger.
        # (Already verified above.)


class TestRefreshTheme:
    """refresh_theme() should apply updated styles without error."""

    def test_refresh_theme_applies_styles(self):
        console = DebugConsole(app=None)
        # Should not raise
        console.refresh_theme()

        # Verify widgets have non-empty stylesheets
        assert console._header.styleSheet() != ""
        assert console.log_output.styleSheet() != ""
        assert console._export_btn.styleSheet() != ""
        assert console.eval_input.styleSheet() != ""


class TestLogMethod:
    """The log() convenience method should append text."""

    def test_log_appends_message(self):
        console = DebugConsole(app=None)
        console.log("test message")
        assert "test message" in console.log_output.toPlainText()


class TestQtLogHandler:
    """QtLogHandler should forward log records to the text widget."""

    def test_handler_emits_to_widget(self):
        from PySide6.QtWidgets import QTextEdit
        widget = QTextEdit()
        handler = QtLogHandler(widget)
        handler.setFormatter(logging.Formatter('%(message)s'))
        logger = logging.getLogger("test_debug_console_handler_isolated")
        logger.propagate = False  # keep the test record out of root handlers (other consoles, pytest's capture)
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)

        logger.info("handler test msg")

        output = widget.toPlainText()
        assert "handler test msg" in output

        logger.removeHandler(handler)


class TestHandlerOutlivesConsole:
    """Logging after a console's window was destroyed must not raise into the
    code that logged (it failed four 3D tests on CI, where an earlier test's
    app window had been deleted with its console still listening), and an
    error in the handler must not unhook a console that is still alive."""

    def test_a_deleted_console_stops_listening_and_others_still_log(self):
        from shiboken6 import Shiboken
        root = logging.getLogger()
        console, survivor = DebugConsole(app=None), DebugConsole(app=None)
        handler, survivor_handler = console._handler, survivor._handler
        widget = console.log_output
        try:
            Shiboken.delete(console)                # as when its main window is deleted
            assert not Shiboken.isValid(widget)
            assert handler not in root.handlers     # detached on destruction, before any log
            assert survivor_handler in root.handlers
            logging.getLogger("montaris.test").warning("after the console is gone")
            assert "after the console is gone" in survivor.log_output.toPlainText()
        finally:
            root.removeHandler(handler)
            root.removeHandler(survivor_handler)
            Shiboken.delete(survivor)

    def test_a_dead_handler_detaches_without_losing_the_record(self):
        """The next handler still gets the record the dead one dropped."""
        from PySide6.QtWidgets import QTextEdit
        from shiboken6 import Shiboken
        root = logging.getLogger()
        box = QTextEdit()
        dead = QtLogHandler(box)
        received = []

        class _Recorder(logging.Handler):
            def emit(self, record):
                received.append(record.getMessage())

        recorder = _Recorder()
        root.addHandler(dead)
        root.addHandler(recorder)
        try:
            Shiboken.delete(box)
            root.warning("the box is gone")         # must not raise
            assert dead not in root.handlers
            assert received == ["the box is gone"]
        finally:
            root.removeHandler(dead)
            root.removeHandler(recorder)

    def test_a_formatting_error_is_reported_and_the_console_keeps_listening(self):
        root = logging.getLogger()
        console = DebugConsole(app=None)
        handler = console._handler
        try:
            with patch.object(handler, "format", side_effect=RuntimeError("bad record")), \
                 patch.object(handler, "handleError") as reported:
                logging.getLogger("montaris.test").warning("first")
            assert reported.call_count == 1
            assert handler in root.handlers
            logging.getLogger("montaris.test").warning("second")
            assert "second" in console.log_output.toPlainText()
        finally:
            root.removeHandler(handler)

    def test_deleting_only_the_text_box_detaches_the_handler(self):
        from shiboken6 import Shiboken
        root = logging.getLogger()
        console = DebugConsole(app=None)
        handler = console._handler
        try:
            Shiboken.delete(console.log_output)     # the console itself stays alive
            assert Shiboken.isValid(console)
            assert handler not in root.handlers     # detached before any record
        finally:
            root.removeHandler(handler)
            Shiboken.delete(console)

    def test_a_runtime_error_from_a_live_text_box_is_reported_not_detached(self):
        from PySide6.QtWidgets import QTextEdit

        class _FailingBox(QTextEdit):
            def append(self, text):
                raise RuntimeError("live box, bad call")

        root = logging.getLogger()
        box = _FailingBox()
        handler = QtLogHandler(box)
        root.addHandler(handler)
        try:
            with patch.object(handler, "handleError") as reported:
                root.warning("box still alive")
            assert reported.call_count == 1
            assert handler in root.handlers
        finally:
            root.removeHandler(handler)

    def test_a_dead_handler_is_not_formatted_and_detaches(self):
        from PySide6.QtWidgets import QTextEdit
        from shiboken6 import Shiboken
        root = logging.getLogger()
        box = QTextEdit()
        dead = QtLogHandler(box)
        root.addHandler(dead)
        try:
            Shiboken.delete(box)
            with patch.object(dead, "format", side_effect=RuntimeError("never called")) as fmt:
                root.warning("after the box is gone")
            assert fmt.call_count == 0 and dead not in root.handlers
        finally:
            root.removeHandler(dead)

    def test_a_failed_error_report_does_not_stop_the_other_handlers(self):
        """stderr closed: reporting a formatting error fails too; the next
        handler must still get the record and the console stays attached."""
        import io
        root = logging.getLogger()
        console = DebugConsole(app=None)
        handler = console._handler
        received = []

        class _Recorder(logging.Handler):
            def emit(self, record):
                received.append(record.getMessage())

        recorder = _Recorder()
        root.addHandler(recorder)
        closed = io.StringIO()
        closed.close()
        try:
            with patch.object(handler, "format", side_effect=RuntimeError("bad record")), \
                 patch.object(logging, "raiseExceptions", True), \
                 patch("sys.stderr", closed):
                root.warning("still delivered")
            assert received == ["still delivered"]
            assert handler in root.handlers
        finally:
            root.removeHandler(recorder)
            root.removeHandler(handler)
