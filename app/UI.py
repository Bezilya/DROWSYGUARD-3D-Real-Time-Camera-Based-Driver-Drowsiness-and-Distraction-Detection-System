# ==========================================
# DOSYA 4: UI.PY (ARAYÜZ / GÖSTERGE PANELİ)
# ==========================================
# Sol tarafta bilgi paneli, sağ tarafta kamera görüntüsü olan temiz bir arayüz çizer.

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_B = cv2.FONT_HERSHEY_DUPLEX

PANEL_W = 300
VIDEO_W, VIDEO_H = 960, 540
WIN_W, WIN_H = PANEL_W + VIDEO_W, VIDEO_H

# Renkler (BGR)
BG = (32, 30, 28)
CARD = (46, 43, 40)
TRACK = (72, 68, 64)
TEXT = (240, 240, 240)
MUTED = (150, 150, 150)
GREEN = (113, 204, 46)
RED = (60, 76, 231)
ORANGE = (0, 140, 255)
YELLOW = (15, 196, 241)
BLUE = (219, 152, 52)
GRAY = (115, 115, 115)

_scale_x = 1.0
_scale_y = 1.0
_font_scale = 1.0


def _xy(x, y):
    return round(x * _scale_x), round(y * _scale_y)


def _size(w, h):
    return max(1, round(w * _scale_x)), max(1, round(h * _scale_y))


def _rect(img, x, y, w, h, color, thickness=-1):
    x0, y0 = _xy(x, y)
    rw, rh = _size(w, h)
    cv2.rectangle(img, (x0, y0), (x0 + rw, y0 + rh), color, thickness)


def _text(img, s, org, scale=0.5, color=TEXT, thick=1, font=FONT, align="left"):
    scale *= _font_scale
    thick = max(1, round(thick * _font_scale))
    (tw, _), _ = cv2.getTextSize(s, font, scale, thick)
    x, y = _xy(*org)
    if align == "right":
        x -= tw
    elif align == "center":
        x -= tw // 2
    cv2.putText(img, s, (x, y), font, scale, color, thick, cv2.LINE_AA)


def _card(img, x, y, w, h):
    _rect(img, x, y, w, h, CARD)


def _bar(img, x, y, w, h, value, vmax, thresh, color):
    _rect(img, x, y, w, h, TRACK)
    fill = w * max(0.0, min(1.0, value / vmax))
    if fill > 0:
        _rect(img, x, y, fill, h, color)
    tx = x + int(w * max(0.0, min(1.0, thresh / vmax)))
    cv2.line(img, _xy(tx, y - 4), _xy(tx, y + h + 4), TEXT, max(1, round(2 * _font_scale)), cv2.LINE_AA)


def _banner(canvas, text, color, canvas_w):
    x0, y0 = _xy(PANEL_W, 0)
    x1, y1 = _xy(PANEL_W, 0)[0] + canvas_w - x0, _xy(PANEL_W, 46)[1]
    overlay = canvas.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), color, -1)
    cv2.addWeighted(overlay, 0.85, canvas, 0.15, 0, canvas)
    _text(canvas, text, ((PANEL_W + WIN_W) // 2, 32), 0.85, (255, 255, 255), 2, FONT_B, "center")


def render(video, info, width=WIN_W, height=WIN_H):
    """video: işlenmiş kamera karesi, info: göstergeler için değerler sözlüğü. Tek bir pencere görüntüsü döner."""
    global _scale_x, _scale_y, _font_scale
    width = max(1, int(width))
    height = max(1, int(height))
    _scale_x = width / WIN_W
    _scale_y = height / WIN_H
    _font_scale = min(_scale_x, _scale_y)
    canvas = np.full((height, width, 3), BG, dtype=np.uint8)

    # --- Video (oranı bozmadan sağ bölüme sığdır) ---
    vh, vw = video.shape[:2]
    video_x = round(PANEL_W * _scale_x)
    video_w = width - video_x
    video_h = height
    s = min(video_w / vw, video_h / vh)
    nw, nh = int(vw * s), int(vh * s)
    small = cv2.resize(video, (nw, nh), interpolation=cv2.INTER_AREA)
    ox = video_x + (video_w - nw) // 2
    oy = (video_h - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = small

    face = info["face"]
    cal = info["calibrated"]
    emergency_countdown = info.get("emergency_countdown_sec")
    emergency_result = info.get("emergency_call_result")

    # --- Durum belirleme (öncelik: uyku > dikkat dağınıklığı > esneme) ---
    if emergency_countdown is not None:
        state, scol = f"CALL 112 IN {int(emergency_countdown + 0.999)}s", RED
    elif emergency_result == "opened":
        state, scol = "CALL SCREEN OPENED", RED
    elif emergency_result == "failed":
        state, scol = "CALL SETUP FAILED", RED
    elif info.get("hand_detected", False):
        state, scol = "HAND DETECTED", ORANGE
    elif not face:
        state, scol = "NO FACE", GRAY
    elif not cal:
        state, scol = f"CALIBRATING {int(info['calib_progress'] * 100)}%", BLUE
    elif info["sleepy"]:
        state, scol = "SLEEPY", RED
    elif info["yawning"]:
        state, scol = "YAWNING DETECTED", YELLOW
    elif info["distracted"]:
        state, scol = "LOOK AT THE ROAD", ORANGE
    elif info.get("phone_warning", False):
        state, scol = "PUT PHONE AWAY", ORANGE
    else:
        state, scol = "ACTIVE", GREEN

    # --- Video üstü uyarılar ---
    if emergency_countdown is not None:
        _banner(
            canvas,
            f"EMERGENCY CALL IN {int(emergency_countdown + 0.999)}s",
            RED,
            width,
        )
    elif emergency_result == "opened":
        _banner(canvas, "CALL SCREEN OPENED - CONFIRM THE CALL", RED, width)
    elif emergency_result == "failed":
        _banner(canvas, "CALL SCREEN FAILED - CHECK PHONE SETUP", RED, width)
    elif info.get("hand_detected", False):
        _banner(canvas, "HAND DETECTED", ORANGE, width)
    elif info.get("show_alerts") and face and cal:
        if info["sleepy"]:
            _banner(canvas, "DROWSINESS ALERT", RED, width)
            x0, y0 = _xy(PANEL_W, 0)
            x1, y1 = width - 1, height - 1
            cv2.rectangle(canvas, (x0, y0), (x1, y1), RED, max(1, round(6 * _font_scale)))
        elif info["yawning"]:
            _banner(canvas, "YOU ARE YAWNING", YELLOW, width)
        elif info["distracted"]:
            _banner(canvas, "LOOK AT THE ROAD", ORANGE, width)
        elif info.get("phone_warning", False):
            _banner(canvas, "PUT PHONE AWAY", ORANGE, width)

    # --- Sol panel ---
    X, W = 16, PANEL_W - 32
    _text(canvas, "DRIVER MONITORING", (X, 34), 0.62, TEXT, 1, FONT_B)
    _text(canvas, "Graduation Project", (X, 54), 0.42, MUTED)

    # Durum kutusu
    _rect(canvas, X, 68, W, 52, scol)
    _text(canvas, state, (X + W // 2, 103), 0.85 if len(state) < 12 else 0.7, (255, 255, 255), 2, FONT_B, "center")

    # Göz kartı
    y = 132
    _card(canvas, X, y, W, 86)
    eye_label = "EYES · MODEL" if info.get("eye_model", False) else "EYES"
    _text(canvas, eye_label, (X + 12, y + 26), 0.45 if info.get("eye_model", False) else 0.5, MUTED)
    if face and cal:
        if info["eyes_closed"]:
            txt, col = "CLOSED", RED
        elif info.get("eyes_closing", False):
            txt, col = "CLOSING", ORANGE
        else:
            txt, col = "OPEN", GREEN
    else:
        txt, col = "--", MUTED
    _text(canvas, txt, (X + W - 12, y + 26), 0.6, col, 2, FONT, "right")
    ear = info["ear"] if face else 0.0
    warning_thresh = info.get("eye_warning_thresh", info["eye_thresh"])
    _bar(canvas, X + 12, y + 42, W - 24, 10, ear, 0.45, warning_thresh, col if face and cal else TRACK)
    _text(canvas, f"EAR {ear:.2f}   alert {warning_thresh:.2f}", (X + 12, y + 74), 0.42, MUTED)

    # Ağız kartı
    y = 228
    _card(canvas, X, y, W, 86)
    mouth_label = "YAWN DETECTION" if info.get("mouth_model", False) else "MOUTH"
    _text(canvas, mouth_label, (X + 12, y + 26), 0.42 if info.get("mouth_model", False) else 0.5, MUTED)
    if face:
        txt, col = ("YAWNING", YELLOW) if info["yawning"] else ("NORMAL", GREEN)
    else:
        txt, col = "--", MUTED
    _text(canvas, txt, (X + W - 12, y + 26), 0.6, col, 2, FONT, "right")
    mar = info["mar"] if face else 0.0
    _bar(canvas, X + 12, y + 42, W - 24, 10, mar, 0.8, info["mar_thresh"], col if face else TRACK)
    _text(canvas, f"MAR {mar:.2f}   threshold {info['mar_thresh']:.2f}", (X + 12, y + 74), 0.42, MUTED)

    # Baş ve bakış kartı
    y = 324
    _card(canvas, X, y, W, 78)
    _text(canvas, "HEAD", (X + 12, y + 24), 0.5, MUTED)
    gaze_labels = {
        "CALIBRATING": "CALIBRATING",
        "FORWARD": "FORWARD",
        "LOOKING LEFT": "LOOKING LEFT",
        "LOOKING RIGHT": "LOOKING RIGHT",
        "LOOKING DOWN": "LOOKING DOWN",
        "LOOKING UP": "LOOKING UP",
        "DOWN (PHONE?)": "DOWN (PHONE?)",
    }
    gaze = gaze_labels.get(info["gaze"], info["gaze"]) if face else "--"
    _text(canvas, gaze, (X + W - 12, y + 24), 0.45, TEXT, 1, FONT, "right")
    cols = [("PITCH", info["pitch"]), ("YAW", info["yaw"]), ("ROLL", info["roll"])]
    cw = (W - 24) // 3
    for i, (name, val) in enumerate(cols):
        cx = X + 12 + i * cw
        _text(canvas, f"{val:+.0f}" if face else "--", (cx, y + 56), 0.7, TEXT, 2)
        _text(canvas, name, (cx, y + 71), 0.38, MUTED)

    # İstatistik kartı (2x2)
    y = 410
    _card(canvas, X, y, W, 98)
    stats = [
        (str(info["blinks"]), "BLINKS"),
        (str(info.get("phone_looks", 0)), "PHONE LOOKS"),
        (f"{info['perclos']:.1f}%", "PERCLOS"),
        (str(info["yawns"]), "YAWNS"),
    ]
    for i, (val, name) in enumerate(stats):
        cx = X + 12 + (i % 2) * (W // 2)
        cy = y + 28 + (i // 2) * 46
        _text(canvas, val, (cx, cy), 0.8, TEXT, 2)
        _text(canvas, name, (cx, cy + 14), 0.38, MUTED)

    # Alt bilgi
    runtime_seconds = max(0, int(info.get("camera_runtime_sec", 0)))
    runtime_minutes, seconds = divmod(runtime_seconds, 60)
    hours, minutes = divmod(runtime_minutes, 60)
    footer = (
        f"CAM {info['cam_idx']}  TIME {hours:02d}:{minutes:02d}:{seconds:02d}"
        "  |  q quit  r recalibrate"
    )
    if emergency_countdown is not None:
        footer += "  c cancel call"
    _text(canvas, footer, (X, WIN_H - 14), 0.34, MUTED)
    return canvas