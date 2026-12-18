import math
import os
import queue
import threading

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame


class AudioAlertPlayer:
    ALERT_NAMES = ("dikkat", "esneme", "uyku")
    PAN_POSITIONS = ("left", "center", "right")
    MODES = ("mono", "stereo")

    def __init__(self, audio_paths, mode="mono", pan="center"):
        self._audio_paths = dict(audio_paths)
        self._mode = mode
        self._pan = pan
        self._channel_gains(mode, pan)

        self._requests = queue.Queue()
        self._lock = threading.Lock()
        self._pending_alarms = set()
        self._active_alarm = None
        self._channel = None
        self._closing = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="audio-alert-player",
            daemon=True,
        )
        self._thread.start()

    @staticmethod
    def _channel_gains(mode, pan):
        if mode not in AudioAlertPlayer.MODES:
            raise ValueError(f"Unknown audio mode: {mode}")
        if pan not in AudioAlertPlayer.PAN_POSITIONS:
            raise ValueError(f"Unknown stereo pan position: {pan}")

        if mode == "mono":
            gain = 1 / math.sqrt(2)
            return gain, gain

        angle = {
            "left": 0,
            "center": math.pi / 4,
            "right": math.pi / 2,
        }[pan]
        return math.cos(angle), math.sin(angle)

    def play(self, alarm, mode=None, pan=None):
        if alarm not in self.ALERT_NAMES:
            raise ValueError(f"Unknown audio alert: {alarm}")
        selected_mode = self._mode if mode is None else mode
        selected_pan = self._pan if pan is None else pan
        gains = self._channel_gains(selected_mode, selected_pan)

        with self._lock:
            if (
                self._closing.is_set()
                or alarm in self._pending_alarms
                or alarm == self._active_alarm
            ):
                return False
            self._pending_alarms.add(alarm)
            self._requests.put((alarm, gains))
        return True

    def stop(self, alarm):
        with self._lock:
            if alarm == self._active_alarm:
                channel = self._channel
                self._active_alarm = None
                self._pending_alarms.discard(alarm)
            else:
                channel = None
        if channel is not None:
            channel.stop()

    def _run(self):
        try:
            pygame.mixer.init(
                frequency=44100,
                size=-16,
                channels=2,
                buffer=512,
            )
        except pygame.error as exc:
            print(f"[HATA] Ses motoru başlatılamadı: {exc}")
            return

        sounds = {}
        for alarm in self.ALERT_NAMES:
            path = self._audio_paths.get(alarm)
            if path is None or not os.path.isfile(path):
                print(f"[HATA] {alarm} alarm sesi bulunamadı: {path}")
                continue
            try:
                sounds[alarm] = pygame.mixer.Sound(path)
            except (pygame.error, OSError) as exc:
                print(f"[HATA] {alarm} alarm sesi yüklenemedi ({path}): {exc}")

        print(f"[INFO] {len(sounds)}/{len(self.ALERT_NAMES)} alarm sesi yüklendi.")
        channel = pygame.mixer.Channel(0)
        with self._lock:
            self._channel = channel
        try:
            while not self._closing.is_set():
                try:
                    alarm, gains = self._requests.get(timeout=0.1)
                except queue.Empty:
                    continue
                with self._lock:
                    self._pending_alarms.discard(alarm)
                    self._active_alarm = alarm
                if self._closing.is_set():
                    break

                sound = sounds.get(alarm)
                if sound is None:
                    with self._lock:
                        self._active_alarm = None
                    continue
                try:
                    channel.set_volume(*gains)
                    channel.play(sound, loops=-1 if alarm == "uyku" else 0)
                    while channel.get_busy() and not self._closing.wait(0.02):
                        pass
                    channel.stop()
                except pygame.error as exc:
                    print(f"[HATA] {alarm} alarm sesi çalınamadı: {exc}")
                finally:
                    with self._lock:
                        self._active_alarm = None
        finally:
            channel.stop()
            pygame.mixer.quit()

    def close(self):
        self._closing.set()
        self._thread.join(timeout=2)
        if self._thread.is_alive():
            print("[UYARI] Ses çalma iş parçacığı kapanmayı tamamlayamadı.")
