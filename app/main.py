import cv2
import mediapipe.python.solutions.face_mesh as mp_face_mesh
import mediapipe.python.solutions.hands as mp_hands
import mediapipe.python.solutions.drawing_utils as mp_drawing
import numpy as np
from . import config as cfg
from . import utils
from . import UI as ui
from .audio_alerts import AudioAlertPlayer
from .alert_history import AlertHistory
from .phone_detector import PhoneDetector
import sys
import time
import os
import subprocess
import tkinter as tk
from tkinter import messagebox
from collections import deque
from PIL import Image, ImageTk

# ------------------------------------------
# KAMERAYI OTOMATİK BUL
# Yüzünü gören gerçek kamerayı seçer. OBS Virtual Camera gibi donuk/siyah
# yer tutucu görüntü veren sanal kameraları atlar. Çalışan indeksi hatırlar.
# ------------------------------------------
CAM_COUNT = 5
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAST_CAM_FILE = os.path.join(PROJECT_ROOT, "last_camera.txt")

# Kamerada yüz var mı diye bakmak için ayrı, hafif bir MediaPipe
probe_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                   min_detection_confidence=0.5)
face_detector = cv2.CascadeClassifier(
    os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
)
if face_detector.empty():
    raise RuntimeError("OpenCV Haar yüz algılayıcısını yükleyemedi.")

def sees_face(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if probe_mesh.process(rgb).multi_face_landmarks is not None:
        return True
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return len(
        face_detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
    ) > 0

def try_open(idx):
    """(cap, yüz_var_mı, canlı_mı) döner. Açılmaz/siyahsa (None, False, False).
    canlı_mı: ardışık kareler farklıysa gerçek kamera, tıpatıp aynıysa donuk yer tutucu."""
    for backend in (cv2.CAP_AVFOUNDATION, cv2.CAP_ANY):
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            cap.release()
            continue
        frame, prev = None, None
        face = False
        max_diff = 0.0
        for i in range(40):          # let camera settle before checking frames
            ok, f = cap.read()
            if ok:
                frame = f
                if prev is not None:
                    max_diff = max(max_diff, float(cv2.absdiff(f, prev).mean()))
                prev = f
                if i >= 8 and i % 2 == 0 and f.mean() > 3:
                    if sees_face(f):
                        face = True
                        break
        live = face or max_diff > 0.05
        if frame is not None and frame.mean() > 3:
            hh, ww = frame.shape[:2]
            print(f"[INFO] Kamera indeksi {idx}: görüntü var ({ww}x{hh}), yüz: {'VAR' if face else 'yok'}, "
                  f"canlı: {'evet' if live else 'HAYIR (donuk/sanal kamera)'}")
            return cap, face, live
        print(f"[UYARI] Kamera indeksi {idx} açıldı ama görüntü siyah/boş, atlanıyor.")
        cap.release()
    return None, False, False

def find_camera(start):
    """Select a face-detecting camera; never treat a virtual placeholder as a fallback."""
    camera_indices = (
        ((start + i) % CAM_COUNT for i in range(CAM_COUNT))
        if cfg.AUTO_DETECT_CAMERA
        else (cfg.CAMERA_INDEX,)
    )
    for idx in camera_indices:
        cap, face, _live = try_open(idx)
        if cap is None:
            continue
        if face:
            return cap, idx
        cap.release()
    print(
        "[HATA] Yüz algılanan kamera bulunamadı. Sanal/yer tutucu kameralar "
        "atlandı. ManyCam/OBS uygulamalarını kapatın, doğrudan dizüstü "
        "kamerasına bakın ve main.py dosyasını yeniden başlatın."
    )
    return None, None

def load_last_cam():
    try:
        with open(LAST_CAM_FILE) as fh:
            return int(fh.read().strip())
    except Exception:
        return cfg.CAMERA_INDEX

def save_last_cam(idx):
    try:
        with open(LAST_CAM_FILE, "w") as fh:
            fh.write(str(idx))
    except Exception:
        pass

print("[INFO] Kamera aranıyor, lütfen kameraya bak...")
closed_log = deque()
ear_hist = deque(maxlen=cfg.EAR_SMOOTH_FRAMES)
cap, cam_idx = find_camera(cfg.CAMERA_INDEX)
if cap is None:
    print("[HATA] Uygun web kamerası bulunamadı. macOS kamera iznini kontrol edin.")
    sys.exit()
camera_started_at = time.monotonic()
closed_log.append((camera_started_at - cfg.PERCLOS_WINDOW_SEC, False))
alert_history = AlertHistory(cfg.PROJECT_ROOT)
save_last_cam(cam_idx)
print(f"[INFO] Kullanılan kamera indeksi: {cam_idx}  |  Çıkış: 'q'  |  Yeniden kalibrasyon: 'r'")

# MediaPipe Face Mesh
face_mesh = mp_face_mesh.FaceMesh(
    refine_landmarks=True,
    min_detection_confidence=cfg.MIN_DETECTION_CONFIDENCE,
    min_tracking_confidence=cfg.MIN_TRACKING_CONFIDENCE
)
hand_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=cfg.HAND_DETECTION_CONFIDENCE,
    min_tracking_confidence=cfg.HAND_TRACKING_CONFIDENCE,
)
if cfg.USE_EYE_CLASSIFIER and cfg.USE_MRL_EYE_CLASSIFIER:
    raise RuntimeError(
        "USE_EYE_CLASSIFIER ve USE_MRL_EYE_CLASSIFIER aynı anda açılamaz; "
        "yalnızca bir göz modeli seçin."
    )
eye_classifier = None
mrl_eye_classifier = None
if cfg.USE_MRL_EYE_CLASSIFIER:
    mrl_eye_classifier = utils.load_mrl_eye_classifier(cfg.MRL_EYE_MODEL_PATH)
elif cfg.USE_EYE_CLASSIFIER:
    eye_classifier = utils.load_eye_classifier(cfg.EYE_MODEL_PATH)
mouth_classifier = (
    utils.load_eye_classifier(cfg.MOUTH_MODEL_PATH)
    if cfg.USE_MOUTH_CLASSIFIER
    else None
)
phone_detector = PhoneDetector(
    cfg.PHONE_DETECTOR_MODEL_PATH, cfg.PHONE_DETECTOR_MIN_CONFIDENCE
)
if cfg.USE_EYE_CLASSIFIER and eye_classifier is None:
    print("[UYARI] Eğitilmiş göz modeli bulunamadı; EAR tabanlı göz tespiti kullanılacak. "
          "Model için önce python3 train_model.py çalıştırın.")
else:
    if eye_classifier is not None:
        print("[INFO] Eğitilmiş Open/Closed göz modeli yüklendi.")
    elif mrl_eye_classifier is not None:
        print("[INFO] MRL HistGradientBoosting göz modeli yüklendi (EAR ile doğrulanıyor).")
    else:
        print("[INFO] Göz modeli config.py üzerinden devre dışı.")
if cfg.USE_MOUTH_CLASSIFIER and mouth_classifier is None:
    print("[UYARI] Eğitilmiş esneme modeli bulunamadı; MAR tabanlı esneme tespiti kullanılacak.")
else:
    if mouth_classifier is not None:
        print("[INFO] Eğitilmiş yawn/no_yawn modeli yüklendi.")
    else:
        print("[INFO] Esneme modeli config.py üzerinden devre dışı.")

# --- DEĞİŞKENLER ---
YAWN_TOTAL = 0           # Toplam esneme sayısı
BLINK_TOTAL = 0          # Toplam göz kırpma sayısı
PHONE_LOOK_TOTAL = 0
eyes_closed_since = None
blink_closed_since = None
eye_warning_since = None
mouth_open_since = None
yawn_reported = False
closed_log = deque()     # (zaman, göz kapalı mı) -> PERCLOS için
ear_hist = deque(maxlen=cfg.EAR_SMOOTH_FRAMES)
phone_glance_active = False
phone_glance_inactive_since = None
calibrated = not cfg.USE_CALIBRATION
eye_thresh = cfg.EYE_AR_THRESH
open_ear = cfg.EYE_AR_THRESH / cfg.CALIB_RATIO
calib_vals = []
gaze_calib_vals = []
yaw_calib_vals = []
pitch_calib_vals = []
neutral_gaze = None
neutral_yaw = None
neutral_pitch = None
prev_small = None
static_frames = 0        # Görüntü ardışık donuk kalırsa kamera otomatik değişir
static_camera_warned = False
emergency_countdown_started = None
emergency_recovery_since = None
emergency_call_result = None
perclos_eye_closed = False
perclos_open_since = None
distraction_history_since = None
previous_distracted = False
previous_hand_detected = False
previous_phone_detected = False

def reset_state():
    global eyes_closed_since, blink_closed_since, mouth_open_since
    global yawn_reported
    global phone_glance_active, phone_glance_inactive_since
    global calibrated, calib_vals, gaze_calib_vals, yaw_calib_vals
    global pitch_calib_vals, neutral_gaze, neutral_yaw, neutral_pitch
    global eye_warning_since, open_ear, prev_small, static_frames, static_camera_warned
    global emergency_countdown_started, emergency_recovery_since, emergency_call_result
    global perclos_eye_closed, perclos_open_since, distraction_history_since
    global previous_distracted, previous_hand_detected, previous_phone_detected
    eyes_closed_since = blink_closed_since = eye_warning_since = None
    mouth_open_since = None
    yawn_reported = False
    closed_log.clear()
    ear_hist.clear()
    phone_glance_active = False
    phone_glance_inactive_since = None
    calibrated = not cfg.USE_CALIBRATION
    open_ear = cfg.EYE_AR_THRESH / cfg.CALIB_RATIO
    calib_vals = []
    gaze_calib_vals = []
    yaw_calib_vals = []
    pitch_calib_vals = []
    neutral_gaze = None
    neutral_yaw = None
    neutral_pitch = None
    prev_small = None
    static_frames = 0
    static_camera_warned = False
    emergency_countdown_started = None
    emergency_recovery_since = None
    emergency_call_result = None
    closed_log.append((time.monotonic() - cfg.PERCLOS_WINDOW_SEC, False))
    perclos_eye_closed = False
    perclos_open_since = None
    distraction_history_since = None
    previous_distracted = False
    previous_hand_detected = False
    previous_phone_detected = False

def reset_perclos_history(now):
    global perclos_eye_closed, perclos_open_since
    closed_log.clear()
    closed_log.append((now - cfg.PERCLOS_WINDOW_SEC, False))
    perclos_eye_closed = False
    perclos_open_since = None

def open_emergency_dialer():
    """Open the configured emergency number in the macOS calling app."""
    if sys.platform != "darwin":
        print("[HATA] Acil arama ekranı yalnızca macOS'ta destekleniyor.")
        return False
    try:
        subprocess.run(
            ["open", f"tel:{cfg.EMERGENCY_PHONE_NUMBER}"],
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"[HATA] Acil arama ekranı açılamadı: {exc}")
        return False
    return True

root = tk.Tk()
root.title("Driver Monitoring System (DMS) - Graduation Project")
root.configure(bg="#201e1c")
root.attributes("-fullscreen", True)
display = tk.Label(root, bg="#201e1c", bd=0, highlightthickness=0)
display.pack(fill=tk.BOTH, expand=True)
root.update_idletasks()
root.focus_force()
pending_key = None

def request_close():
    global pending_key
    pending_key = "q"

def handle_key(event):
    global pending_key
    key = event.keysym.lower()
    if key in ("q", "r"):
        pending_key = key

root.bind("<KeyPress>", handle_key)
root.protocol("WM_DELETE_WINDOW", request_close)
audio_player = AudioAlertPlayer(
    cfg.AUDIO_PATHS,
    mode=cfg.AUDIO_MODE,
    pan=cfg.AUDIO_PAN,
)

while True:
    root.update()
    if pending_key == "q":
        break
    if pending_key == "r":
        reset_state()
        print("[INFO] Kalibrasyon baştan başlıyor. Gözlerin normal açıkken kameraya bak.")
    pending_key = None

    ret, frame = cap.read()
    if not ret:
        print("[UYARI] Kamera bağlantısı kesildi, tekrar aranıyor...")
        cap.release()
        cap, cam_idx = find_camera(cam_idx)
        if cap is None:
            print("[HATA] Kamera bulunamadı!")
            break
        reset_state()
        continue

    # --- DONUK GÖRÜNTÜ KORUMASI (OBS gibi sanal kamera açılırsa otomatik başka kameraya geç) ---
    small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_NEAREST)
    if prev_small is not None and float(cv2.absdiff(small, prev_small).mean()) < 0.02:
        static_frames += 1
    else:
        static_frames = 0
    prev_small = small
    if static_frames > 90:
        if cfg.AUTO_DETECT_CAMERA:
            print("[UYARI] Görüntü donuk, yüz gören başka kamera aranıyor...")
            cap.release()
            cap, cam_idx = find_camera(cam_idx + 1)
            if cap is None:
                print("[HATA] Yüz gören kamera bulunamadı. OBS/ManyCam gibi sanal kameraları kapatın.")
                break
            save_last_cam(cam_idx)
            reset_state()
            continue
        if not static_camera_warned:
            print("[UYARI] Kamera görüntüsü donuk. Kamera indeksi ayarını ve kamera izinlerini kontrol et.")
            static_camera_warned = True

    frame = cv2.flip(frame, 1)  # Ayna modu
    classifier_frame = frame
    h, w, _ = frame.shape
    now = time.time()

    # --- GECE GÖRÜŞÜ İYİLEŞTİRME (CLAHE) ---
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_ch = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
    frame = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)  # renk korunur, ışık dengelenir

    # --- MEDIAPIPE İŞLEME ---
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)
    hand_results = hand_detector.process(rgb_frame)
    hand_detected = bool(hand_results.multi_hand_landmarks)
    if hand_detected:
        for hand_landmarks in hand_results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
            )

    info = {
        "face": False, "calibrated": calibrated, "calib_progress": len(calib_vals) / cfg.CALIB_FRAMES,
        "ear": 0.0, "eye_thresh": eye_thresh,
        "eye_warning_thresh": eye_thresh * cfg.EYE_WARNING_RATIO,
        "eyes_closed": False, "eyes_closing": False,
        "mar": 0.0, "mar_thresh": cfg.MOUTH_AR_THRESH, "yawning": False,
        "pitch": 0.0, "yaw": 0.0, "roll": 0.0, "gaze": "--",
        "blinks": BLINK_TOTAL, "phone_looks": PHONE_LOOK_TOTAL,
        "perclos": 0.0, "yawns": YAWN_TOTAL,
        "camera_runtime_sec": time.monotonic() - camera_started_at,
        "sleepy": False, "distracted": False, "phone_warning": False,
        "hand_detected": hand_detected,
        "cam_idx": cam_idx, "show_alerts": cfg.SHOW_ALERTS,
        "emergency_countdown_sec": None, "emergency_call_result": emergency_call_result,
    }
    new_yawn = False

    if results.multi_face_landmarks:
        for face_lms in results.multi_face_landmarks:
            phone_warning = phone_detector.detect(classifier_frame)

            # Göz ve Ağız Noktaları
            left_eye = utils.get_landmark_coords(face_lms, [362, 385, 387, 263, 373, 380], w, h)
            right_eye = utils.get_landmark_coords(face_lms, [33, 160, 158, 133, 153, 144], w, h)
            mouth = utils.get_landmark_coords(face_lms, [13, 14, 78, 308], w, h)

            # Hesaplamalar
            left_ear = utils.calculate_ear(left_eye)
            right_ear = utils.calculate_ear(right_eye)
            ear_raw = (left_ear + right_ear) / 2.0
            ear_hist.append(ear_raw)
            ear = sum(ear_hist) / len(ear_hist)      # yumuşatılmış EAR
            mar = utils.calculate_mar(mouth)
            eye_predictions = None
            if mrl_eye_classifier is not None:
                left_crop = utils.crop_eye(
                    classifier_frame, left_eye, scale=cfg.MRL_EYE_CROP_SCALE
                )
                right_crop = utils.crop_eye(
                    classifier_frame, right_eye, scale=cfg.MRL_EYE_CROP_SCALE
                )
                eye_predictions = (
                    utils.classify_mrl_eye(mrl_eye_classifier, left_crop),
                    utils.classify_mrl_eye(mrl_eye_classifier, right_crop),
                )
            elif eye_classifier is not None:
                left_crop = utils.crop_eye(frame, left_eye)
                right_crop = utils.crop_eye(frame, right_eye)
                eye_predictions = (
                    utils.classify_eye(eye_classifier, left_crop),
                    utils.classify_eye(eye_classifier, right_crop),
                )
            mouth_prediction = None
            if mouth_classifier is not None:
                mouth_crop = utils.crop_landmarks(frame, mouth, scale=2.0)
                mouth_prediction = utils.classify_eye(mouth_classifier, mouth_crop)
            p1, p2, pitch, yaw, roll = utils.get_head_pose(face_lms, w, h)
            gaze_features = utils.get_gaze_features(face_lms)
            gaze = utils.classify_gaze(
                gaze_features,
                neutral_gaze,
                cfg.GAZE_HORIZONTAL_TOLERANCE,
                cfg.GAZE_VERTICAL_TOLERANCE,
            )

            # --- KALİBRASYON ---
            if not calibrated:
                if ear_raw >= cfg.CALIB_MIN_EAR:
                    calib_vals.append(ear_raw)
                    if eye_predictions is None or any(
                        state == 1 for state in eye_predictions
                    ):
                        gaze_calib_vals.append(gaze_features)
                        yaw_calib_vals.append(yaw)
                        pitch_calib_vals.append(pitch)
                if len(calib_vals) >= cfg.CALIB_FRAMES:
                    open_ear = float(np.median(calib_vals))
                    eye_thresh = max(0.15, min(0.27, open_ear * cfg.CALIB_RATIO))
                    if gaze_calib_vals:
                        neutral_gaze = tuple(
                            float(value)
                            for value in np.median(gaze_calib_vals, axis=0)
                        )
                    if yaw_calib_vals:
                        neutral_yaw = float(np.median(yaw_calib_vals))
                    if pitch_calib_vals:
                        neutral_pitch = float(np.median(pitch_calib_vals))
                    calibrated = True
                    print(f"[INFO] Kalibrasyon tamamlandı. Normal EAR: {open_ear:.2f} -> Eşik: {eye_thresh:.2f}")
                    if neutral_gaze is not None:
                        print(
                            "[INFO] Bakış merkezi ve doğal baş konumu kalibre edildi. "
                            "Kalibrasyon sırasında kameraya düz bakın."
                        )

            mouth_open = utils.is_mouth_open(
                mar, mouth_prediction, cfg.MOUTH_AR_THRESH
            )
            mouth_activity = utils.is_mouth_activity(
                mar, mouth_prediction, cfg.MOUTH_AR_THRESH
            )

            # --- DURUM HESAPLARI ---
            eyes_closed = False
            eyes_closing = False
            effective_eye_closing = False
            sleepy = False
            distracted = False
            distraction_reasons = []
            if calibrated:
                eyes_closed = utils.is_eye_closed(ear, eye_thresh, eye_predictions)
                eyes_closing = utils.is_eye_closing(
                    ear,
                    eye_thresh,
                    cfg.EYE_WARNING_RATIO,
                )

                # Ignore brief open-eye classification spikes in the PERCLOS log.
                perclos_eye_closed, perclos_open_since = (
                    utils.update_perclos_eye_state(
                        eyes_closed,
                        now,
                        perclos_eye_closed,
                        perclos_open_since,
                        cfg.PERCLOS_OPEN_GRACE_SEC,
                    )
                )
                closed_log.append((now, perclos_eye_closed))
                while len(closed_log) > 2 and closed_log[1][0] <= now - cfg.PERCLOS_WINDOW_SEC:
                    closed_log.popleft()

                # 1. Göz kapalılığı + göz kırpma sayımı
                if eyes_closed:
                    if eyes_closed_since is None:
                        eyes_closed_since = now
                else:
                    eyes_closed_since = None

                blink_closing = utils.is_blink_closing(
                    left_ear, right_ear, open_ear
                )
                if blink_closing:
                    if blink_closed_since is None:
                        blink_closed_since = now
                else:
                    if blink_closed_since is not None:
                        blink_duration = now - blink_closed_since
                        if cfg.BLINK_MIN_SEC <= blink_duration < cfg.EYE_CLOSED_SEC:
                            BLINK_TOTAL += 1
                    blink_closed_since = None
                closed_long_enough = (
                    eyes_closed_since is not None
                    and now - eyes_closed_since >= cfg.EYE_CLOSED_SEC
                )
                effective_eye_closing = eyes_closing and not mouth_activity
                early_eye_warning, eye_warning_since = utils.update_eye_warning(
                    effective_eye_closing,
                    now,
                    eye_warning_since,
                    cfg.EYE_WARNING_SEC,
                )
                sleepy = utils.is_sleepy(
                    closed_long_enough,
                    early_eye_warning,
                    mouth_activity,
                )
                # A calibrated head turn beyond the configured threshold triggers distraction.
                head_turned = utils.is_head_turned(
                    yaw,
                    neutral_yaw,
                    cfg.YAW_RIGHT_THRESH,
                    cfg.YAW_LEFT_THRESH,
                )
                head_tilted = utils.is_head_tilted(
                    pitch,
                    neutral_pitch,
                    cfg.PITCH_DOWN_THRESH,
                    cfg.PITCH_UP_THRESH,
                )
                looking_down = gaze == "LOOKING DOWN"
                if head_turned:
                    distraction_reasons.append(
                        f"baş dönüşü (yaw={utils.head_yaw_delta(yaw, neutral_yaw):+.0f}°)"
                    )
                if head_tilted:
                    distraction_reasons.append(
                        f"baş eğimi (pitch={utils.head_pitch_delta(pitch, neutral_pitch):+.0f}°)"
                    )
                if looking_down:
                    distraction_reasons.append("bakış aşağı")
                distracted = bool(distraction_reasons)
            else:
                distraction_reasons = []

            # 3. Esneme (her esneme bir kez sayılır)
            yawning, mouth_open_since, yawn_reported, new_yawn = (
                utils.update_yawn_state(
                    mouth_open,
                    now,
                    mouth_open_since,
                    yawn_reported,
                    cfg.YAWN_OPEN_SEC,
                )
            )
            if new_yawn:
                YAWN_TOTAL += 1

            perclos = utils.calculate_perclos(closed_log, now, cfg.PERCLOS_WINDOW_SEC)
            displayed_yaw = utils.head_yaw_delta(yaw, neutral_yaw)
            displayed_pitch = utils.head_pitch_delta(pitch, neutral_pitch)
            PHONE_LOOK_TOTAL, phone_glance_active, phone_glance_inactive_since = (
                utils.update_phone_glance_count(
                    phone_warning,
                    now,
                    PHONE_LOOK_TOTAL,
                    phone_glance_active,
                    phone_glance_inactive_since,
                )
            )

            # --- GÖSTERGE PANELİ İÇİN DEĞERLER ---
            info.update({
                "face": True, "calibrated": calibrated, "calib_progress": len(calib_vals) / cfg.CALIB_FRAMES,
                "ear": ear, "eye_thresh": eye_thresh, "eyes_closed": eyes_closed,
                "eyes_closing": effective_eye_closing,
                "eye_model": eye_predictions is not None,
                "mouth_model": mouth_prediction is not None,
                "mar": mar, "yawning": yawning,
                "pitch": displayed_pitch, "yaw": displayed_yaw, "roll": roll, "gaze": gaze,
                "blinks": BLINK_TOTAL, "phone_looks": PHONE_LOOK_TOTAL,
                "perclos": perclos, "camera_runtime_sec": time.monotonic() - camera_started_at,
                "yawns": YAWN_TOTAL, "sleepy": sleepy, "distracted": distracted,
                "phone_warning": phone_warning,
            })

            # Görüntü üstünde sadece sade işaretler: göz/ağız noktaları ve baş yönü çizgisi
            for p in list(left_eye) + list(right_eye):
                cv2.circle(frame, tuple(p.astype(int)), 2, (113, 204, 46), -1, cv2.LINE_AA)
            for p in mouth:
                cv2.circle(frame, tuple(p.astype(int)), 2, (15, 196, 241), -1, cv2.LINE_AA)
            cv2.line(frame, p1, p2, (219, 152, 52), 3, cv2.LINE_AA)  # baş yönü
    else:
        # Yüz kaybolunca sayaçlar eski değerde takılı kalmasın
        eyes_closed_since = blink_closed_since = eye_warning_since = None
        perclos_eye_closed = False
        perclos_open_since = None
        mouth_open_since = None
        yawn_reported = False
        ear_hist.clear()
        PHONE_LOOK_TOTAL, phone_glance_active, phone_glance_inactive_since = (
            utils.update_phone_glance_count(
                False,
                now,
                PHONE_LOOK_TOTAL,
                phone_glance_active,
                phone_glance_inactive_since,
            )
        )
        info["phone_looks"] = PHONE_LOOK_TOTAL
        info["camera_runtime_sec"] = time.monotonic() - camera_started_at
        if calibrated:
            closed_log.append((now, False))
            while len(closed_log) > 2 and closed_log[1][0] <= now - cfg.PERCLOS_WINDOW_SEC:
                closed_log.popleft()
            info["perclos"] = utils.calculate_perclos(
                closed_log, now, cfg.PERCLOS_WINDOW_SEC
            )

    if (
        emergency_countdown_started is None
        and emergency_call_result is None
        and calibrated
        and info["face"]
        and info["eyes_closed"]
        and info["perclos"] >= cfg.PERCLOS_EMERGENCY_THRESHOLD
    ):
        emergency_countdown_started = now
        emergency_recovery_since = None
        print(
            f"[UYARI] PERCLOS {info['perclos']:.1f}% (eşik "
            f"{cfg.PERCLOS_EMERGENCY_THRESHOLD:.1f}%). "
            f"{cfg.EMERGENCY_CALL_COUNTDOWN_SEC} saniye sonra "
            f"{cfg.EMERGENCY_PHONE_NUMBER} arama ekranı açılacak."
        )

    if emergency_countdown_started is not None:
        if (
            info["face"]
            and not info["eyes_closed"]
        ):
            if emergency_recovery_since is None:
                emergency_recovery_since = now
            elif now - emergency_recovery_since >= cfg.EMERGENCY_RECOVERY_SEC:
                emergency_countdown_started = None
                emergency_call_result = "recovered"
                reset_perclos_history(now)
                info["perclos"] = 0.0
                print("[INFO] Gözler açıldı; acil arama geri sayımı iptal edildi.")
        else:
            emergency_recovery_since = None

        if emergency_countdown_started is not None:
            remaining = (
                cfg.EMERGENCY_CALL_COUNTDOWN_SEC
                - (now - emergency_countdown_started)
            )
            if remaining <= 0:
                emergency_countdown_started = None
                emergency_call_result = (
                    "opened" if open_emergency_dialer() else "failed"
                )
            else:
                info["emergency_countdown_sec"] = remaining
        info["emergency_call_result"] = emergency_call_result

    if (
        emergency_countdown_started is None
        and emergency_call_result in ("opened", "failed")
    ):
        if info["face"] and not info["eyes_closed"]:
            if emergency_recovery_since is None:
                emergency_recovery_since = now
            elif now - emergency_recovery_since >= cfg.EMERGENCY_RECOVERY_SEC:
                emergency_call_result = None
                emergency_recovery_since = None
                reset_perclos_history(now)
                info["perclos"] = 0.0
                print("[INFO] Gözler açıldı; izleme yeni PERCLOS penceresiyle devam ediyor.")
        else:
            emergency_recovery_since = None

    if info["distracted"]:
        if distraction_history_since is None:
            distraction_history_since = now
    else:
        distraction_history_since = None

    if info["sleepy"]:
        audio_player.play("uyku")
    else:
        audio_player.stop("uyku")
    if new_yawn:
        audio_player.play("esneme")
    if (
        info["distracted"] and not previous_distracted
    ) or (
        info["hand_detected"] and not previous_hand_detected
    ) or (
        info["phone_warning"] and not previous_phone_detected
    ):
        audio_player.play("dikkat")
    previous_distracted = info["distracted"]
    previous_hand_detected = info["hand_detected"]
    previous_phone_detected = info["phone_warning"]

    alert_history.update(
        {
            "sleepy": info["sleepy"],
            "yawning": info["yawning"],
            "distracted": (
                info["distracted"]
                and distraction_history_since is not None
                and now - distraction_history_since
                >= cfg.DISTRACTION_HISTORY_DELAY_SEC
            ),
        },
        time.monotonic() - camera_started_at,
        {"distracted": ", ".join(distraction_reasons) if info["face"] else ""},
    )

    window_w = max(1, root.winfo_width())
    window_h = max(1, root.winfo_height())
    canvas = ui.render(frame, info, window_w, window_h)
    image = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)))
    display.configure(image=image)
    display.image = image
    root.update_idletasks()

cap.release()
phone_detector.close()
hand_detector.close()
audio_player.close()
counts = {label: 0 for label in AlertHistory.ALERT_LABELS.values()}
for event in alert_history.events:
    counts[event["label"]] += 1
summary_lines = [
    "Bu oturumdaki uyarılar:",
    *(f"{label}: {count}" for label, count in counts.items()),
]
if alert_history.events:
    summary_lines.extend(("", "Son uyarılar:"))
    for event in alert_history.events[-5:]:
        total_seconds = int(event["elapsed_seconds"])
        minutes, seconds = divmod(total_seconds, 60)
        summary_lines.append(
            f"{minutes:02d}:{seconds:02d} - {event['label']}"
        )
else:
    summary_lines.append("Bu oturumda uyarı kaydedilmedi.")
messagebox.showinfo("Oturum özeti", "\n".join(summary_lines), parent=root)
root.destroy()