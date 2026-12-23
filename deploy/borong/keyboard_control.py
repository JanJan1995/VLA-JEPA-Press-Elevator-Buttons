"""Terminal keys update task state only; all robot writes stay on the control thread."""
import os
import select
import sys
import termios
import threading
import time
import tty
from dataclasses import dataclass


@dataclass(frozen=True)
class ControlSnapshot:
    generation: int
    running: bool
    home_requested: bool
    homing: bool
    quit_requested: bool = False


class TaskControl:
    def __init__(self):
        self._lock = threading.Lock()
        self._generation = 0
        self._running = False
        self._home_requested = False
        self._homing = False
        self._quit = False
        self._error = None

    def snapshot(self):
        with self._lock:
            if self._error is not None:
                raise RuntimeError('Keyboard input failed') from self._error
            return ControlSnapshot(self._generation, self._running, self._home_requested, self._homing, self._quit)

    def key(self, key):
        with self._lock:
            if key == 'q':
                self._quit = True
                self._running = False
                self._generation += 1
                return
            if self._homing or self._home_requested:
                return  # HOME cannot queue an automatic restart or repeated homing.
            if key == 's':
                self._running = not self._running
                self._generation += 1
            elif key == 'h':
                self._running = False
                self._home_requested = True
                self._generation += 1

    def current(self, generation):
        state = self.snapshot()
        return state.running and state.generation == generation and not state.home_requested and not state.homing

    def begin_home(self):
        with self._lock:
            self._running = False
            self._home_requested = False
            self._homing = True

    def end_home(self):
        with self._lock:
            self._homing = False
            self._running = False
            self._generation += 1

    def finish_task(self, generation):
        with self._lock:
            if self._generation == generation:
                self._running = False
                self._generation += 1

    def fail(self, error):
        with self._lock:
            self._running = False
            self._generation += 1
            self._error = error


def require_terminal():
    if not sys.stdin.isatty():
        raise RuntimeError('Keyboard execution requires a terminal. Use ssh -t; do not pipe stdin.')


class TerminalControl(TaskControl):
    """s/h without Enter; a stdout pipe to tee is supported. Ctrl+C remains SIGINT."""
    def __init__(self):
        super().__init__()
        self._stop = threading.Event()
        self._thread = None
        self._fd = None
        self._original = None

    def __enter__(self):
        require_terminal()
        self._fd = sys.stdin.fileno()
        self._original = termios.tcgetattr(self._fd)
        try:
            tty.setcbreak(self._fd)
            termios.tcflush(self._fd, termios.TCIFLUSH)
            self._thread = threading.Thread(target=self._read, name='borong-keyboard', daemon=True)
            self._thread.start()
        except BaseException:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._original)
            raise
        return self

    def _read(self):
        escape = ''
        escaped_at = 0.
        try:
            while not self._stop.is_set():
                if not select.select([self._fd], [], [], .02)[0]:
                    continue
                data = os.read(self._fd, 1)
                if not data:
                    raise EOFError('Terminal input closed')
                char = data.decode('ascii', errors='ignore')
                if not char:
                    continue
                if escape and time.monotonic() - escaped_at > .1:
                    escape = ''
                if char == '\x1b':
                    escape = 'start'; escaped_at = time.monotonic(); continue
                if escape == 'start':
                    escape = 'sequence' if char in '[O' else ''
                    if escape: continue
                elif escape == 'sequence':
                    if '@' <= char <= '~': escape = ''
                    continue  # Never interpret escape-sequence payload as s/h.
                self.key(char.lower())
        except BaseException as exc:
            if not self._stop.is_set():
                self.fail(exc)

    def __exit__(self, *_):
        self._stop.set()
        try:
            if self._thread is not None:
                self._thread.join(timeout=1.)
        finally:
            if self._original is not None:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._original)
