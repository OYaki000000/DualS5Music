import colorsys
import ctypes
import ctypes.util
import faulthandler
import random
import re
import subprocess
import os
import sys
import tempfile
import threading
import traceback
import time
import zlib
from collections import deque

import av
import numpy as np
# the Linux executable ships with its own PortAudio
if getattr(sys, "frozen", False) and sys.platform.startswith("linux"):
    _find = ctypes.util.find_library
    _pa = os.path.join(sys._MEIPASS, "libportaudio.so.2")
    ctypes.util.find_library = lambda n: _pa if n == "portaudio" else _find(n)
import sounddevice as sd
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor, QPainter
from PyQt5.QtWidgets import (QApplication, QCheckBox, QColorDialog, QComboBox, QFileDialog, QHBoxLayout,
                             QLabel, QLineEdit, QMessageBox, QPushButton, QSlider, QVBoxLayout, QWidget)

HERE = os.path.dirname(os.path.abspath(__file__))
DLL = os.path.join(HERE, "hidapi.dll")
if sys.platform == "win32" and os.path.exists(DLL):
    os.environ["PATH"] = HERE + os.pathsep + os.environ["PATH"]
    os.add_dll_directory(HERE)
    ctypes.WinDLL(DLL)          # stays loaded for the hidapi used by pydualsense

try:
    from pydualsense import pydualsense
    from pydualsense.enums import ConnectionType
except (ImportError, OSError) as e:
    sys.exit(f"pydualsense failed: {e}\nInstall it and put hidapi.dll in {HERE}")

RATE = 48000
SONY_BLUE = (0, 0, 255)           # classic light bar blue
HOP = RATE // 100               # one analysis step every 10 ms


def bt_report(report_id, payload):
    """Appends the CRC32 the DualSense requires over Bluetooth."""
    body = bytes([report_id]) + bytes(payload[:-4])
    return body + zlib.crc32(b"\xa2" + body).to_bytes(4, "little")


def open_log():
    exe = sys.executable if getattr(sys, "frozen", False) else __file__
    for folder in (os.path.dirname(os.path.abspath(exe)), tempfile.gettempdir()):
        try:
            return open(os.path.join(folder, "DualSenseMusic_log.txt"), "a", encoding="utf-8")
        except OSError:
            pass


LOG = open_log()
faulthandler.enable(LOG)        # also records native crashes (access violations)
shown_errors = set()


def log(*parts):
    print(*parts, file=LOG, flush=True)


def on_error(kind, value, tb):
    """Without this, PyQt5 closes the program on any error inside a button or timer."""
    text = "".join(traceback.format_exception(kind, value, tb))
    log(text)
    if str(value) not in shown_errors and QApplication.instance():
        shown_errors.add(str(value))
        QMessageBox.critical(None, "Error", f"{value}\n\nDetails in {LOG.name}")


sys.excepthook = on_error
threading.excepthook = lambda a: log("".join(
    traceback.format_exception(a.exc_type, a.exc_value, a.exc_traceback)))


ORDERS = ("Random", "Rainbow", "Reverse rainbow", "Custom")
RAINBOW = ["#ff0000", "#ff7f00", "#ffff00", "#00ff00", "#00ffff", "#0000ff", "#8b00ff"]


class Controller(pydualsense):
    """Fixes what pydualsense sends: classic rumble disables audio haptics,
    the volume is set to 0 and Bluetooth needs a different format."""

    def init(self):
        self.lock = threading.Lock()
        self.last_write, self.seq = 0.0, 0
        super().init()

    def determineConnectionType(self):
        try:
            self.device.get_feature_report(b"\x05", 41)  # enables full mode over Bluetooth
        except (OSError, TypeError) as e:
            log("Report 0x05:", e)
        for _ in range(20):
            kind = super().determineConnectionType()
            if kind != ConnectionType.ERROR:
                break
        return kind

    def prepareReport(self):
        r = super().prepareReport()
        if self.conType == ConnectionType.USB:
            r[1] = 0x20 | 0x80      # speaker volume and audio routing
            r[2] = 0x04 | 0x80      # light bar and preamp
            r[6] = 0x64             # speaker at maximum; volume is applied to the audio
            r[8] = 3 << 4           # output to the internal speaker
            r[38] = 0x02            # preamp gain
            return r
        p = bytearray(77)           # report 0x31 without the ID
        p[0] = (self.seq & 0x0F) << 4
        p[1] = 0x10
        common = 2
        p[common + 1] = 0x04        # light bar only
        if self.seq < 10:           # release the light from the connection animation
            p[common + 38] = 0x02
            p[common + 41] = 0x02
        p[common + 44:common + 47] = bytes(self.light.TouchpadColor)
        self.seq += 1
        return bt_report(0x31, p)

    def writeReport(self, report):
        bluetooth = self.conType == ConnectionType.BT
        if bluetooth and time.perf_counter() - self.last_write < 0.03:
            return                  # do not flood the link: audio needs it
        self.last_write = time.perf_counter()
        with self.lock:
            super().writeReport(report)

    def send_audio(self, report):
        with self.lock:
            self.device.write(report)


class Pad:
    def __init__(self):
        self.dev, self.error = None, ""

    @property
    def bluetooth(self):
        return bool(self.dev) and self.dev.conType == ConnectionType.BT

    def open(self):
        self.close()
        ds = Controller()
        try:
            ds.init()
        except Exception as e:
            self.error = str(e)
            log("Controller:", e)
            return False
        self.dev = ds
        return True

    def send(self, rgb):
        if self.dev and self.dev.connected:
            self.dev.light.setColorI(*rgb)      # pydualsense sends it from its own thread

    def close(self):
        if self.dev:
            try:
                self.dev.close()
            except (OSError, RuntimeError) as e:
                log("Controller:", e)
            self.dev = None


class BtStream:
    """Audio (Opus) and haptics through report 0x36."""

    latency = 0.06
    error = ""

    def __init__(self, main):
        self.main, self.active = main, True
        self.enc = av.CodecContext.create("libopus", "w")
        self.enc.sample_rate, self.enc.layout, self.enc.format = 48000, "stereo", "flt"
        self.enc.bit_rate = 160000
        self.enc.options = {"application": "lowdelay", "vbr": "off", "frame_duration": "10"}
        self.enc.open()
        self.seq = 0
        self.thread = threading.Thread(target=self.run, daemon=True)

    def start(self):
        self.thread.start()

    def report(self, opus, haptic):
        p = bytearray(397)
        p[0] = (self.seq & 0x0F) << 4
        p[1:4] = 0x90, 0x3F, 0xA0           # control: speaker volume
        p[8], p[10] = 0x64, 0x09
        p[66:77] = (0x91, 0x07, 0xFE, 0x40, 0x40, 0x40, 0x40, 0x40,
                    self.seq & 0xFF, 0x93, 0xC8)
        p[77:77 + len(opus)] = opus
        p[277:279] = 0x92, 0x40
        p[279:279 + len(haptic)] = haptic
        self.seq += 1
        return bt_report(0x36, p)

    def next_block(self):
        """480 samples at 45 kHz plus 32 haptic samples, or None at the end."""
        m, t = self.main, self.main.track
        k = m.pos // 512                    # 1 packet = 512 samples at 48 kHz
        if k * 480 >= len(t.audio45):
            return None
        chunk = np.zeros(480, np.float32)
        part = t.audio45[k * 480:(k + 1) * 480]
        chunk[:len(part)] = part
        m.pos = min((k + 1) * 512, len(t.audio))
        return chunk, t.haptic3k[k * 32:(k + 1) * 32]

    def run(self):
        m = self.main
        if sys.platform == "win32":
            ctypes.windll.winmm.timeBeginPeriod(1)
        n, due = 0, time.perf_counter()
        try:
            while self.active:
                block = self.next_block()
                if block is None:
                    break
                chunk, low = (block[0] * m.vol).astype(np.float32), block[1]
                frame = av.AudioFrame.from_ndarray(
                    np.repeat(chunk, 2).reshape(1, -1), format="flt", layout="stereo")
                frame.sample_rate, frame.pts = 48000, n * 480
                hap = np.clip(low * m.gain, -1, 1)
                hap = np.repeat((hap * 127).astype(np.int8), 2).tobytes()
                for packet in self.enc.encode(frame):
                    m.pad.dev.send_audio(self.report(bytes(packet)[:200], hap))
                n += 1
                due = max(due + 480 / 45000, time.perf_counter() - 0.085)
                time.sleep(max(0, due - time.perf_counter()))
        except Exception as e:
            self.error = str(e)
            log(traceback.format_exc())
        finally:
            self.active = False
            if sys.platform == "win32":
                ctypes.windll.winmm.timeEndPeriod(1)

    def abort(self):
        self.active = False
        if self.thread.is_alive():
            self.thread.join()

    def close(self):
        self.abort()


class Capture:
    #Records whatever the computer is playing (loopback of the default output)

    def __init__(self):
        self.sos = butter(4, 180, "low", fs=RATE, output="sos")
        self.data = np.zeros((0, 2), np.float32)        # columns: audio, bass
        self.lock = threading.Lock()
        self.level, self.beats, self.active, self.error = 0.0, 0, True, ""
        self.zi, self.peak, self.previous, self.since = np.zeros((2, 2)), 0.05, 0.0, 0
        self.recent = deque([0.0], 50)
        self.thread = self.audio = None
        if sys.platform == "win32":
            self.start_wasapi()
        else:
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()

    def start_wasapi(self):
        #Windows: PortAudio loopback with a callback (PyAudioWPatch)
        import pyaudiowpatch as pyaudio
        self.audio = pyaudio.PyAudio()
        try:
            device = self.audio.get_default_wasapi_loopback()
            if "Wireless Controller" in device["name"] or "DualSense" in device["name"]:
                raise ValueError("The DualSense is the default output. Choose your speakers or "
                                 "headphones as the default and try again.")
            rate, channels = int(device["defaultSampleRate"]), device["maxInputChannels"]

            def received(data, frames, _time, _status):
                try:
                    x = np.frombuffer(data, np.float32).reshape(-1, channels)[:, :2].mean(axis=1)
                    if rate != RATE:
                        n = round(len(x) * RATE / rate)
                        x = np.interp(np.arange(n) * len(x) / n, np.arange(len(x)), x)
                    self.process(x.astype(np.float32))
                except Exception as e:
                    self.error, self.active = str(e), False
                    log(traceback.format_exc())
                    return None, pyaudio.paAbort
                return None, pyaudio.paContinue

            self.stream = self.audio.open(format=pyaudio.paFloat32, channels=channels, rate=rate,
                                          input=True, input_device_index=device["index"],
                                          frames_per_buffer=rate // 100, stream_callback=received)
        except Exception:
            self.audio.terminate()
            raise

    def process(self, x):
        low, self.zi = sosfilt(self.sos, x, zi=self.zi)
        with self.lock:
            new = np.column_stack((x, low)).astype(np.float32)
            self.data = np.concatenate((self.data, new))[-RATE // 10:]   # max 100 ms
        energy = float(np.sqrt(np.mean(low ** 2)))
        self.peak = max(energy, self.peak * 0.998, 0.05)
        value, self.since = energy / self.peak, self.since + 1
        if (value - self.previous > 0.08 and self.since > 25
                and value > max(0.25, np.mean(self.recent) * 1.3)):
            self.beats, self.since = self.beats + 1, 0
        self.recent.append(value)
        self.level, self.previous = value, value

    def run(self):
        try:
            import soundcard as sc
            speaker = sc.default_speaker()
            if "Wireless Controller" in speaker.name or "DualSense" in speaker.name:
                raise ValueError("The DualSense is the default output. Choose your speakers or "
                                 "headphones as the default and try again.")
            mic = sc.get_microphone(speaker.id, include_loopback=True)
            with mic.recorder(samplerate=RATE, channels=2, blocksize=HOP * 4) as rec:
                while self.active:
                    x = rec.record(numframes=HOP).mean(axis=1).astype(np.float32)
                    if not len(x):
                        continue
                    self.process(x)
        except Exception as e:
            self.error = str(e)
            log(traceback.format_exc())
        self.active = False

    def read(self, n):
        with self.lock:
            out, self.data = self.data[:n], self.data[n:]
        return np.pad(out, ((0, n - len(out)), (0, 0)))

    def stop(self):
        self.active = False
        if self.thread:
            self.thread.join(timeout=1)
        if self.audio:
            self.stream.stop_stream()
            self.stream.close()
            self.audio.terminate()


class LiveBtStream(BtStream):
    def next_block(self):
        capture = self.main.capture
        if not capture or not capture.active:
            return None
        d = capture.read(512)
        chunk = np.interp(np.arange(480) * 512 / 480, np.arange(512), d[:, 0])
        return chunk, d[::16, 1]


class Track:
    def __init__(self, path):
        data, rate = sf.read(path, dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if rate != RATE:
            mono = resample_poly(mono, RATE, rate).astype(np.float32)
        peak = float(np.abs(mono).max()) or 1.0
        self.audio = mono / peak

        low = sosfilt(butter(4, 180, "low", fs=RATE, output="sos"), self.audio)
        self.audio45 = resample_poly(self.audio, 15, 16).astype(np.float32)   # Bluetooth rate
        self.haptic3k = resample_poly(low, 1, 16).astype(np.float32)
        self.haptic = low.astype(np.float32)

        # bass envelope and beat detection
        n = len(low) // HOP
        env = np.sqrt(np.mean(low[:n * HOP].reshape(n, HOP) ** 2, axis=1))
        env /= np.percentile(env, 98) + 1e-9
        self.env = np.clip(env, 0, 1)
        self.beats = np.zeros(n, dtype=int)     # beat count up to each instant
        count, last = 0, -100
        for i in range(1, n):
            recent = self.env[max(0, i - 50):i].mean()
            rising = self.env[i] - self.env[i - 1] > 0.08
            if rising and self.env[i] > max(0.25, recent * 1.3) and i - last > 25:
                count, last = count + 1, i
            self.beats[i] = count


class Light(QWidget):
    def __init__(self):
        super().__init__()
        self.color = QColor(0, 0, 0)
        self.setMinimumHeight(90)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        for grow, alpha in ((24, 35), (12, 75), (0, 255)):
            c = QColor(self.color)
            c.setAlpha(alpha)
            p.setBrush(c)
            p.drawRoundedRect(self.rect().adjusted(40 - grow, 32 - grow, grow - 40, grow - 32),
                              14 + grow, 14 + grow)


def media_key(code, action):
    """Presses a media key: the system picks the most recent player."""
    if sys.platform == "win32":
        ctypes.windll.user32.keybd_event(code, 0, 0, 0)     # press
        ctypes.windll.user32.keybd_event(code, 0, 2, 0)     # release
    else:
        try:
            subprocess.Popen(["playerctl", action])
        except FileNotFoundError:
            log("Install playerctl to control media players.")


class Main(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DualS5Music")
        self.resize(520, 380)
        self.pad, self.track, self.stream = Pad(), None, None
        self.pos, self.level = 0, 0.0
        self.capture, self.color = None, QColor(*SONY_BLUE)

        lay = QVBoxLayout(self)
        lay.setSpacing(12)
        self.light = Light()
        lay.addWidget(self.light)
        self.status = QLabel()
        self.status.setWordWrap(True)
        lay.addWidget(self.status)

        self.devices = QComboBox()
        lay.addWidget(self.devices)

        row = QHBoxLayout()
        for text, slot in (("Open music", self.load), ("Play / pause", self.toggle),
                           ("Stop", self.stop), ("Connect controller", self.connect_pad)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        self.hex = QLineEdit(self.color.name())
        self.hex.setPlaceholderText("#RRGGBB")
        self.hex.setMaxLength(7)
        self.hex.setFixedWidth(80)
        self.hex.textEdited.connect(self.type_color)
        self.hex.editingFinished.connect(lambda: self.hex.setText(self.color.name()))
        row.addWidget(self.hex)
        lay.addLayout(row)

        row = QHBoxLayout()
        self.live = QCheckBox("Play computer audio")
        self.live.clicked.connect(self.toggle_live)
        row.addWidget(self.live)
        b = QPushButton("Light colour")
        b.clicked.connect(self.pick_color)
        row.addWidget(b)
        lay.addLayout(row)

        row = QHBoxLayout()
        self.cycle = QCheckBox("New colour on each beat")
        self.hue, self.last_beat = random.random(), None
        row.addWidget(self.cycle)
        self.order = QComboBox()
        self.order.addItems(ORDERS)
        row.addWidget(self.order)
        self.custom = QLineEdit("#ff0000 #00ff00 #0000ff")
        self.custom.setPlaceholderText("#ff0000 #00ff00 #0000ff")
        self.custom.setEnabled(False)
        self.order.currentTextChanged.connect(lambda t: self.custom.setEnabled(t == "Custom"))
        row.addWidget(self.custom, 1)
        self.step = -1
        lay.addLayout(row)

        self.seek = QSlider(Qt.Horizontal)
        self.seek.sliderReleased.connect(self.do_seek)
        lay.addWidget(self.seek)

        self.volume = self.slider(lay, "Volume", 40)
        self.strength = self.slider(lay, "Haptics", 50)
        self.bright = self.slider(lay, "Light brightness", 100)
        self.haptics_on = QCheckBox("Enable haptic feedback")
        self.haptics_on.setChecked(True)
        lay.addWidget(self.haptics_on)

        self.touch, self.arrows = False, (False, False)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(16)
        self.connect_pad()

    def slider(self, lay, name, value):
        row = QHBoxLayout()
        label = QLabel(name)
        label.setFixedWidth(110)
        s = QSlider(Qt.Horizontal)
        s.setRange(0, 100)
        s.setValue(value)
        number = QLabel(f"{value}%")
        number.setFixedWidth(40)
        s.valueChanged.connect(lambda v: number.setText(f"{v}%"))
        for w in (label, s, number):
            row.addWidget(w)
        lay.addLayout(row)
        return s

    def connect_pad(self):
        self.close_stream()
        found = self.pad.open()
        self.devices.clear()
        apis = sd.query_hostapis()
        for i, d in enumerate(sd.query_devices()):
            name = d["name"]
            if d["max_output_channels"] >= 4 and ("Wireless Controller" in name or "DualSense" in name):
                api = apis[d["hostapi"]]["name"]
                self.devices.addItem(f"{name} ({api})", i)
                if "WASAPI" in api:
                    self.devices.setCurrentIndex(self.devices.count() - 1)
        if not found:
            text = "Controller not found. Plug in the cable or pair it over Bluetooth. " + self.pad.error
        elif self.pad.bluetooth:
            text = "Controller connected over Bluetooth: audio goes straight to it."
        elif self.devices.count():
            text = "Controller connected over USB."
        else:
            text = "Controller connected over USB, but the 4-channel audio device is missing."
        self.devices.setEnabled(found and not self.pad.bluetooth)
        self.status.setText(text)

    def load(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open music", "", "Audio (*.mp3 *.wav *.flac *.ogg)")
        if path:
            self.open_track(path)

    def open_track(self, path):
        self.stop()
        try:
            self.track = Track(path)
        except Exception as e:
            QMessageBox.warning(self, "Could not open file", str(e))
            return False
        self.path = os.path.abspath(path)
        self.seek.setRange(0, len(self.track.audio))
        self.setWindowTitle(f"DualS5Music: {os.path.basename(path)}")
        return True

    def skip(self, step):
        """Own file playing: next/previous file in its folder. Otherwise: media keys."""
        if not (self.stream and self.stream.active and not self.capture):
            if step > 0:
                media_key(0xB0, "next")
            else:
                media_key(0xB1, "previous")
            return
        folder = os.path.dirname(self.path)
        files = sorted((os.path.join(folder, f) for f in os.listdir(folder)
                        if f.lower().endswith((".mp3", ".wav", ".flac", ".ogg"))), key=str.lower)
        index = files.index(self.path) if self.path in files else 0
        if self.open_track(files[(index + step) % len(files)]):
            self.toggle()

    def beat_color(self):
        order = self.order.currentText()
        if order == "Random":
            return tuple(int(c * 255) for c in colorsys.hsv_to_rgb(self.hue, 1.0, 1.0))
        if order == "Custom":
            codes = re.findall(r"[0-9a-fA-F]{6}", self.custom.text())
            colors = ["#" + c for c in codes] or [self.color.name()]
        else:
            colors = RAINBOW if order == "Rainbow" else RAINBOW[::-1]
        c = QColor(colors[self.step % len(colors)])
        return c.red(), c.green(), c.blue()

    def pick_color(self):
        color = QColorDialog.getColor(self.color, self, "Light colour")
        if color.isValid():
            self.color = color
            self.hex.setText(color.name())
            self.cycle.setChecked(False)

    def type_color(self, text):
        match = re.fullmatch(r"#?([0-9a-fA-F]{6})", text.strip())
        if match:                           # apply only once the code is complete
            self.color = QColor("#" + match.group(1))
            self.cycle.setChecked(False)

    def toggle_live(self, wanted):
        self.close_stream()                 # also unchecks the button
        if not wanted:
            return
        if not self.pad.dev or (not self.pad.bluetooth and self.devices.currentData() is None):
            self.status.setText('Click "Connect controller" first.')
            return
        self.update_gains()
        try:
            self.capture = Capture()
            if self.pad.bluetooth:
                self.stream = LiveBtStream(self)
            else:
                self.stream = sd.OutputStream(device=self.devices.currentData(), samplerate=RATE,
                                              channels=4, dtype="float32", latency="low",
                                              callback=self.live_callback)
            self.stream.start()
        except Exception as e:
            self.close_stream()
            QMessageBox.warning(self, "Audio error", str(e))
            return
        self.live.setChecked(True)

    def live_callback(self, out, frames, _time, _status):
        d = self.capture.read(frames)
        out[:, 0:2] = d[:, 0:1] * self.vol
        out[:, 2:4] = np.clip(d[:, 1:2] * self.gain, -1, 1)

    def callback(self, out, frames, _time, _status):
        out.fill(0)
        a, b = self.pos, min(self.pos + frames, len(self.track.audio))
        n = b - a
        out[:n, 0:2] = self.track.audio[a:b, None] * self.vol        # channels 1-2: speaker
        out[:n, 2:4] = np.clip(self.track.haptic[a:b, None] * self.gain, -1, 1)  # 3-4: haptics
        self.pos = b
        if n < frames:
            raise sd.CallbackStop

    def update_gains(self):
        self.vol = (self.volume.value() / 100) ** 2
        self.gain = self.strength.value() / 100 * 2.5 if self.haptics_on.isChecked() else 0.0

    def toggle(self):
        if self.stream and self.stream.active:
            self.close_stream()
            return
        bt = self.pad.bluetooth
        if not self.track or not self.pad.dev or (not bt and self.devices.currentData() is None):
            self.status.setText("Open a song and click \"Connect controller\".")
            return
        self.close_stream()
        if self.pos >= len(self.track.audio):
            self.pos = 0
        self.update_gains()
        try:
            if bt:
                self.stream = BtStream(self)
                self.stream.start()
                return
            self.stream = sd.OutputStream(device=self.devices.currentData(), samplerate=RATE,
                                          channels=4, dtype="float32", callback=self.callback)
            self.stream.start()
        except Exception as e:
            self.stream = None
            QMessageBox.warning(self, "Audio error", f"{e}\nTry another device from the list.")

    def close_stream(self):
        if self.stream:
            self.stream.abort()
            self.stream.close()
            self.stream = None
        if self.capture:
            self.capture.stop()
            self.capture = None
        self.live.setChecked(False)

    def stop(self):
        self.close_stream()
        self.pos = 0
        self.seek.setValue(0)

    def do_seek(self):
        if self.capture:
            return
        playing = bool(self.stream and self.stream.active)
        self.close_stream()
        self.pos = self.seek.value()
        if playing:
            self.toggle()

    def tick(self):
        pressed = bool(self.pad.dev and self.pad.dev.state.touchBtn)
        if pressed and not self.touch:          # only once per click
            media_key(0xB3, "play-pause")
        self.touch = pressed
        state = self.pad.dev.state if self.pad.dev else None
        arrows = (bool(state and state.DpadLeft), bool(state and state.DpadRight))
        for now, before, step in zip(arrows, self.arrows, (-1, 1)):
            if now and not before:
                self.skip(step)
        self.arrows = arrows
        self.update_gains()
        playing = bool(self.stream and self.stream.active)
        if self.capture and not self.capture.active:        # recording failed
            error = self.capture.error
            self.close_stream()
            self.status.setText(f"Could not record the computer audio: {error}")
            playing = False
        if getattr(self.stream, "error", ""):
            self.status.setText(f"Bluetooth audio stopped: {self.stream.error}")
        level = beats = None
        if playing and self.capture:
            level, beats = self.capture.level, self.capture.beats
        elif playing:
            heard = max(0, self.pos - int(self.stream.latency * RATE))  # compensate latency
            i = min(heard // HOP, len(self.track.env) - 1)
            if i >= 0:
                level, beats = float(self.track.env[i]), int(self.track.beats[i])
            if not self.seek.isSliderDown():
                self.seek.setValue(self.pos)
        base, value = (self.color.red(), self.color.green(), self.color.blue()), 1.0
        if level is not None:
            self.level = max(level, self.level * 0.85)      # fast rise, smooth fall
            value = (0.08 + 0.92 * self.level ** 2) * self.bright.value() / 100
            if self.cycle.isChecked():
                if beats != self.last_beat:     # always clearly different from the previous one
                    self.hue = (self.hue + random.uniform(0.2, 0.8)) % 1.0
                    self.step += 1
                    self.last_beat = beats
                base = self.beat_color()
        rgb = tuple(int(c * value) for c in base)
        self.pad.send(rgb)
        self.light.color = QColor(*rgb)
        self.light.update()

    def closeEvent(self, event):
        self.timer.stop()
        self.close_stream()
        self.pad.send((0, 0, 0))
        time.sleep(0.05)        # give the thread time to turn the light off
        self.pad.close()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = Main()
    window.show()
    sys.exit(app.exec_())