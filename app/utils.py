# ==========================================
# DOSYA 2: UTILS.PY (PROFESYONEL 3D MATEMATİK MOTORU)
# ==========================================

import os

from scipy.spatial import distance as dist
import numpy as np
import cv2

EYE_FEATURE_SIZE = 32
EYE_HOG = cv2.HOGDescriptor(
    (EYE_FEATURE_SIZE, EYE_FEATURE_SIZE),
    (16, 16),
    (8, 8),
    (8, 8),
    9,
)


def extract_eye_features(image):
    """Normalize an eye image and return its compact HOG feature vector."""
    if image is None or image.size == 0:
        raise ValueError("Göz görüntüsü boş olamaz.")
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(
        gray, (EYE_FEATURE_SIZE, EYE_FEATURE_SIZE), interpolation=cv2.INTER_AREA
    )
    normalized = cv2.equalizeHist(resized)
    return EYE_HOG.compute(normalized).reshape(1, -1).astype(np.float32)


def load_eye_classifier(model_path):
    """Load the trained OpenCV eye-state SVM, or return None when not trained yet."""
    if not model_path or not os.path.isfile(model_path):
        return None
    classifier = cv2.ml.SVM_load(model_path)
    if not classifier.isTrained():
        raise RuntimeError(f"Eğitilmiş göz modeli geçersiz: {model_path}")
    return classifier


def load_mrl_eye_classifier(model_path):
    """Load the experimental MRL HistGradientBoosting model and validate its input."""
    if not model_path or not os.path.isfile(model_path):
        raise FileNotFoundError(f"MRL göz modeli bulunamadı: {model_path}")
    from joblib import load

    classifier = load(model_path)
    expected_features = EYE_HOG.getDescriptorSize()
    if getattr(classifier, "n_features_in_", None) != expected_features:
        raise RuntimeError(
            f"MRL göz modeli {expected_features} HOG özelliği beklemiyor."
        )
    if set(getattr(classifier, "classes_", ())) != {0, 1}:
        raise RuntimeError("MRL göz modeli açık (1) ve kapalı (0) sınıflarını içermiyor.")
    return classifier


def classify_eye(classifier, image):
    """Return 1 for an open eye and 0 for a closed eye."""
    if classifier is None:
        raise ValueError("Göz sınıflandırıcısı yüklenmemiş.")
    features = extract_eye_features(image)
    _, prediction = classifier.predict(features)
    return int(prediction[0, 0])


def classify_mrl_eye(classifier, image):
    """Return 1 for an open eye and 0 for a closed eye using the MRL model."""
    if classifier is None:
        raise ValueError("MRL göz sınıflandırıcısı yüklenmemiş.")
    prediction = np.asarray(classifier.predict(extract_eye_features(image))).reshape(-1)
    if prediction.size != 1 or prediction[0] not in (0, 1):
        raise RuntimeError("MRL göz modeli geçersiz bir sınıf tahmini döndürdü.")
    return int(prediction[0])


def crop_landmarks(image, landmarks, scale=1.8):
    """Crop a square region around facial landmarks for image-model inference."""
    points = np.asarray(landmarks, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points):
        raise ValueError("Göz kırpımı için 2D göz noktaları gerekir.")
    height, width = image.shape[:2]
    if height < 2 or width < 2:
        raise ValueError("Kare yüz bölgesi çıkarmak için çok küçük.")
    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    center = points.mean(axis=0)
    side = max(float(np.ptp(points[:, 0])), float(np.ptp(points[:, 1]))) * scale
    side = max(2, int(round(side)))
    x0 = min(width - 2, max(0, int(round(center[0] - side / 2))))
    y0 = min(height - 2, max(0, int(round(center[1] - side / 2))))
    x1 = min(width, max(x0 + 2, int(round(center[0] + side / 2))))
    y1 = min(height, max(y0 + 2, int(round(center[1] + side / 2))))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Yüz bölgesi kamera karesinin dışına çıktı.")
    return image[y0:y1, x0:x1]


def crop_eye(image, eye_landmarks, scale=1.8):
    """Crop a square eye region around MediaPipe landmarks for model inference."""
    return crop_landmarks(image, eye_landmarks, scale)


def calculate_ear(eye_landmarks):
    """Göz Açıklık Oranını (EAR) hesaplar."""
    eye_landmarks = np.asarray(eye_landmarks, dtype=np.float64)
    if eye_landmarks.shape != (6, 2):
        raise ValueError("EAR hesaplaması için tam olarak 6 adet 2D göz noktası gerekir.")
    A = dist.euclidean(eye_landmarks[1], eye_landmarks[5])
    B = dist.euclidean(eye_landmarks[2], eye_landmarks[4])
    C = dist.euclidean(eye_landmarks[0], eye_landmarks[3])
    if C == 0:
        raise ValueError("EAR hesaplaması için gözün yatay genişliği sıfır olamaz.")
    ear = (A + B) / (2.0 * C)
    return ear


def calculate_mar(mouth_landmarks):
    """Ağız Açıklık Oranını (MAR) hesaplar."""
    mouth_landmarks = np.asarray(mouth_landmarks, dtype=np.float64)
    if mouth_landmarks.shape != (4, 2):
        raise ValueError("MAR hesaplaması için tam olarak 4 adet 2D ağız noktası gerekir.")
    vertical = dist.euclidean(mouth_landmarks[0], mouth_landmarks[1])
    horizontal = dist.euclidean(mouth_landmarks[2], mouth_landmarks[3])
    if horizontal == 0:
        raise ValueError("MAR hesaplaması için ağız genişliği sıfır olamaz.")
    mar = vertical / horizontal
    return mar


def calculate_perclos(samples, now, window_sec):
    """Son pencere içindeki göz kapanma süresinin yüzdesini hesaplar."""
    if window_sec <= 0:
        raise ValueError("PERCLOS zaman penceresi sıfırdan büyük olmalıdır.")
    if len(samples) < 2:
        return 0.0

    cutoff = now - window_sec
    total_duration = 0.0
    closed_duration = 0.0
    entries = list(samples)

    for (start, closed), (end, _) in zip(entries, entries[1:]):
        interval_start = max(start, cutoff)
        interval_end = min(end, now)
        duration = max(0.0, interval_end - interval_start)
        total_duration += duration
        if closed:
            closed_duration += duration

    if total_duration == 0:
        return 0.0
    return 100.0 * closed_duration / total_duration


def update_perclos_eye_state(
    eyes_closed, now, perclos_closed, open_since, open_grace_sec
):
    """Debounce brief open-eye detections before adding them to the PERCLOS log."""
    if open_grace_sec < 0:
        raise ValueError("PERCLOS açık-göz toleransı negatif olamaz.")
    if eyes_closed:
        return True, None
    if open_since is None:
        open_since = now
    if now - open_since >= open_grace_sec:
        return False, open_since
    return perclos_closed, open_since


def is_mouth_open(mar, prediction, threshold):
    """Require geometric mouth opening and, when available, a positive model vote."""
    if threshold <= 0:
        raise ValueError("MAR eşiği sıfırdan büyük olmalıdır.")
    if prediction not in (None, 0, 1):
        raise ValueError("Ağız modeli tahmini 0, 1 veya None olmalıdır.")
    return mar > threshold and (prediction is None or prediction == 1)


def is_mouth_activity(mar, prediction, threshold):
    """Detect mouth activity for suppressing eye warnings during a possible yawn."""
    if threshold <= 0:
        raise ValueError("MAR eşiği sıfırdan büyük olmalıdır.")
    if prediction not in (None, 0, 1):
        raise ValueError("Ağız modeli tahmini 0, 1 veya None olmalıdır.")
    return prediction == 1 or mar > threshold


def update_yawn_state(mouth_open, now, opened_since, already_reported, duration):
    """Apply the minimum-open duration and return state plus a one-shot event."""
    if duration <= 0:
        raise ValueError("Esneme süresi sıfırdan büyük olmalıdır.")
    if not mouth_open:
        return False, None, False, False
    if opened_since is None:
        opened_since = now
    yawning = now - opened_since >= duration
    new_yawn = yawning and not already_reported
    return yawning, opened_since, already_reported or yawning, new_yawn


def get_gaze_features(face_landmarks):
    """Return average normalized horizontal and vertical iris positions."""
    landmarks = face_landmarks.landmark
    eye_specs = (
        (468, 33, 133, 159, 145),
        (473, 362, 263, 386, 374),
    )
    horizontal_positions = []
    vertical_positions = []
    for iris_start, corner_a, corner_b, upper_lid, lower_lid in eye_specs:
        iris = np.asarray(
            [(landmarks[i].x, landmarks[i].y) for i in range(iris_start, iris_start + 5)],
            dtype=np.float64,
        )
        iris_center = iris.mean(axis=0)
        x0 = min(landmarks[corner_a].x, landmarks[corner_b].x)
        x1 = max(landmarks[corner_a].x, landmarks[corner_b].x)
        y0 = min(landmarks[upper_lid].y, landmarks[lower_lid].y)
        y1 = max(landmarks[upper_lid].y, landmarks[lower_lid].y)
        if x1 - x0 <= 1e-6 or y1 - y0 <= 1e-6:
            raise ValueError("Göz noktaları bakış yönü hesaplamak için yetersiz.")
        horizontal_positions.append(float((iris_center[0] - x0) / (x1 - x0)))
        vertical_positions.append(float((iris_center[1] - y0) / (y1 - y0)))
    return (
        float(np.median(horizontal_positions)),
        float(np.median(vertical_positions)),
    )


def classify_gaze(features, neutral, horizontal_tolerance, vertical_tolerance):
    """Classify gaze relative to the driver's calibrated neutral gaze."""
    if neutral is None:
        return "CALIBRATING"
    if horizontal_tolerance <= 0 or vertical_tolerance <= 0:
        raise ValueError("Bakış toleransları sıfırdan büyük olmalıdır.")
    horizontal_delta = features[0] - neutral[0]
    vertical_delta = features[1] - neutral[1]
    if abs(horizontal_delta) > horizontal_tolerance:
        return "LOOKING RIGHT" if horizontal_delta > 0 else "LOOKING LEFT"
    if vertical_delta > vertical_tolerance:
        return "LOOKING DOWN"
    if vertical_delta < -vertical_tolerance:
        return "LOOKING UP"
    return "FORWARD"


def head_yaw_delta(yaw, neutral_yaw):
    """Return signed head yaw relative to neutral, normalized across angle wrap."""
    return head_angle_delta(yaw, neutral_yaw)


def head_angle_delta(angle, neutral_angle):
    """Return a signed angle relative to neutral, normalized across angle wrap."""
    if neutral_angle is None:
        return 0.0
    return (angle - neutral_angle + 180.0) % 360.0 - 180.0


def head_pitch_delta(pitch, neutral_pitch):
    """Return signed head pitch relative to neutral."""
    return head_angle_delta(pitch, neutral_pitch)


def is_head_tilted(pitch, neutral_pitch, down_threshold, up_threshold):
    """Detect calibrated downward or upward head tilt using separate thresholds."""
    if down_threshold <= 0 or up_threshold <= 0:
        raise ValueError("Pitch thresholds must be greater than zero.")
    if neutral_pitch is None:
        return False
    delta = head_pitch_delta(pitch, neutral_pitch)
    return delta >= down_threshold or delta <= -up_threshold


def is_head_turned(yaw, neutral_yaw, right_threshold, left_threshold=None):
    """Detect head turns; mirrored camera frames invert the physical yaw direction."""
    left_threshold = right_threshold if left_threshold is None else left_threshold
    if right_threshold <= 0 or left_threshold <= 0:
        raise ValueError("Yaw thresholds must be greater than zero.")
    if neutral_yaw is None:
        return False
    delta = head_yaw_delta(yaw, neutral_yaw)
    threshold = right_threshold if delta < 0 else left_threshold
    return abs(delta) >= threshold


def is_gaze_vertical(gaze):
    return gaze in {"LOOKING UP", "LOOKING DOWN"}


def update_phone_glance_count(
    phone_visible,
    now,
    count,
    glance_active,
    inactive_since,
    rearm_seconds=1.0,
):
    """Count one phone-detection episode, then re-arm after it disappears."""
    if rearm_seconds <= 0:
        raise ValueError("Telefon sayacı yeniden kurma süresi sıfırdan büyük olmalıdır.")
    if phone_visible:
        if not glance_active:
            if inactive_since is None or now - inactive_since >= rearm_seconds:
                count += 1
            glance_active = True
        inactive_since = None
    elif glance_active:
        if inactive_since is None:
            inactive_since = now
        elif now - inactive_since >= rearm_seconds:
            glance_active = False
            inactive_since = None
    return count, glance_active, inactive_since


def is_eye_closing(ear, open_ear, warning_ratio):
    """Detect partial eye closure against the calibrated open-eye EAR."""
    if open_ear <= 0 or not 0 < warning_ratio < 1:
        raise ValueError("EAR kalibrasyonu ve erken uyarı oranı geçersiz.")
    return ear < open_ear * warning_ratio


def is_eye_closed(ear, threshold, predictions, deep_closure_ratio=0.75):
    """Fuse eye-model votes with EAR so open eyes cannot trigger drowsiness."""
    if threshold <= 0 or not 0 < deep_closure_ratio < 1:
        raise ValueError("Göz algılama için EAR eşikleri geçersiz.")
    if predictions is None:
        return ear < threshold * deep_closure_ratio
    if not predictions or any(state not in (0, 1) for state in predictions):
        raise ValueError("Göz modeli tahminleri 0/1 değerlerinden oluşmalıdır.")
    if ear >= threshold:
        return False
    model_confirms_closed = all(state == 0 for state in predictions)
    return model_confirms_closed or ear < threshold * deep_closure_ratio


def is_blink_closing(left_ear, right_ear, open_ear):
    """Detect a blink from both eyes closing, without changing the sleep threshold."""
    if open_ear <= 0:
        raise ValueError("Açık göz EAR kalibrasyonu sıfırdan büyük olmalıdır.")
    lower_eye = min(left_ear, right_ear)
    higher_eye = max(left_ear, right_ear)
    return (
        (lower_eye < open_ear * 0.65 and higher_eye < open_ear * 0.95)
        or lower_eye < open_ear * 0.45
    )


def update_eye_warning(eyes_closing, now, closing_since, duration):
    """Debounce partial eye closure without waiting for both eyes to fully close."""
    if duration <= 0:
        raise ValueError("Göz erken uyarı süresi sıfırdan büyük olmalıdır.")
    if not eyes_closing:
        return False, None
    if closing_since is None:
        closing_since = now
    return now - closing_since >= duration, closing_since


def is_sleepy(closed_long_enough, early_eye_warning, mouth_open):
    """Ignore partial-closure warnings during a yawn, but retain sustained closure."""
    return closed_long_enough or (early_eye_warning and not mouth_open)


def get_landmark_coords(face_landmarks, indices, frame_w, frame_h):
    """MediaPipe koordinat noktalarını pixel koordinatına çevirir."""
    return np.array([(face_landmarks.landmark[i].x * frame_w,
                      face_landmarks.landmark[i].y * frame_h) for i in indices])


def get_head_pose(face_landmarks, w, h):
    """Sürücünün kafasının 3D dönüş açılarını (Pitch, Yaw, Roll) hesaplar.
    Model, görüntü koordinatlarıyla uyumlu: x sağa, y AŞAĞI, z kameradan uzağa.
    Böylece kafa kameraya düz bakarken açılar ~0 çıkar (eski modelde pitch +-180 çıkıyordu).
    Pitch: + kafa aşağı, - kafa yukarı | Yaw: sağa/sola dönüş | Roll: yana yatma."""
    model_points = np.array([
        (0.0, 0.0, 0.0),           # Burun ucu
        (0.0, 330.0, 65.0),        # Çene
        (225.0, -170.0, 135.0),    # Landmark 33; frame is mirrored before face detection.
        (-225.0, -170.0, 135.0),   # Landmark 263.
        (150.0, 150.0, 125.0),     # Landmark 61.
        (-150.0, 150.0, 125.0)     # Landmark 291.
    ], dtype=np.float64)

    idx = [1, 152, 33, 263, 61, 291]
    image_points = np.array(
        [(face_landmarks.landmark[i].x * w, face_landmarks.landmark[i].y * h) for i in idx],
        dtype=np.float64
    )

    focal_length = w
    camera_matrix = np.array([
        [focal_length, 0, w / 2],
        [0, focal_length, h / 2],
        [0, 0, 1]
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1))

    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        raise RuntimeError("Yüz noktalarından baş duruşu hesaplanamadı.")

    # Burnun baktığı yön (kameraya doğru = -z). Çizgi boyu yüz uzaklığına göre sınırlanır.
    depth = float(translation_vector[2][0])
    length = max(40.0, min(150.0, 0.6 * depth))
    (nose_end_point2D, _) = cv2.projectPoints(
        np.array([(0.0, 0.0, -length)]), rotation_vector, translation_vector, camera_matrix, dist_coeffs
    )

    rmat, _ = cv2.Rodrigues(rotation_vector)
    euler_angles = cv2.RQDecomp3x3(rmat)[0]

    pitch = float(euler_angles[0])
    yaw = float(euler_angles[1])
    roll = float(euler_angles[2])

    p1 = (int(image_points[0][0]), int(image_points[0][1]))
    p2 = (int(nose_end_point2D[0][0][0]), int(nose_end_point2D[0][0][1]))

    return p1, p2, pitch, yaw, roll


def detect_gaze(face_landmarks, w, h):
    """Sürücünün gözbebeğinin (iris) konumuna göre nereye baktığını analiz eder."""
    left_iris = face_landmarks.landmark[468] # Sol gözbebeği
    left_corner_inner = face_landmarks.landmark[133]
    left_corner_outer = face_landmarks.landmark[33]

    dx = left_corner_inner.x - left_corner_outer.x
    if dx == 0: return "FORWARD"
    
    ratio = (left_iris.x - left_corner_outer.x) / dx

    upper_lid = face_landmarks.landmark[159]
    lower_lid = face_landmarks.landmark[145]
    dy = lower_lid.y - upper_lid.y
    if dy == 0: return "FORWARD"
    y_ratio = (left_iris.y - upper_lid.y) / dy

    if y_ratio > 0.65:
        return "DOWN (PHONE?)"
    elif ratio < 0.38:
        return "LOOKING RIGHT"
    elif ratio > 0.62:
        return "LOOKING LEFT"
    else:
        return "FORWARD"