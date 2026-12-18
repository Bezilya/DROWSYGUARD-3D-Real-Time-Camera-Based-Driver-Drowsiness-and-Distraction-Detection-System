# ==========================================
# DOSYA 1: CONFIG.PY (YENİ SİSTEM AYARLARI)
# ==========================================

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- SESLİ UYARI AYARLARI ---
AUDIO_PATHS = {
    "dikkat": os.path.join(PROJECT_ROOT, "assets", "audio", "dikkat.mp3"),
    "esneme": os.path.join(PROJECT_ROOT, "assets", "audio", "esneme.mp3"),
    "uyku": os.path.join(PROJECT_ROOT, "assets", "audio", "uyku.wav"),
}
AUDIO_MODE = "stereo"     # "mono" veya "stereo"
AUDIO_PAN = "left"      # Stereo konumu: "left", "center" veya "right"

# --- GÖRSEL UYARI AYARI ---
SHOW_ALERTS = True        # True: Uyarı kutuları ve yazılar ekranda görünür

# --- GÖZ/UYKU AYARLARI ---
EYE_AR_THRESH = 0.22      # Göz kapalılık sınırı (Otomatik kalibrasyon kapalıyken kullanılır)
EYE_CLOSED_SEC = 0.5      # Göz bu kadar uzun süre kapalı kalırsa uyku alarmı ver
EYE_WARNING_RATIO = 0.84  # Sadece açık gözden belirgin biçimde sapan kapanmayı erken uyar.
EYE_WARNING_SEC = 0.8     # Kısa kırpmalar uyarı vermesin; kısmi kapanma kalıcı olmalı.
EAR_SMOOTH_FRAMES = 3     # EAR değerini yumuşatma filtresi (titremeleri önler)

# Göz kırpma: kısa göz kapanması açılınca bir kırpma olarak sayılır
BLINK_MIN_SEC = 0.06
# PERCLOS: son X saniyede gözün kapalı kaldığı sürenin yüzdesi
PERCLOS_WINDOW_SEC = 40
PERCLOS_EMERGENCY_THRESHOLD = 86.0
PERCLOS_OPEN_GRACE_SEC = 0.25  # Kısa sınıflandırma sıçramaları PERCLOS'u kesmesin.
EMERGENCY_CALL_COUNTDOWN_SEC = 5
EMERGENCY_PHONE_NUMBER = "112"
EMERGENCY_RECOVERY_SEC = 1.0

# --- DİKKAT DAĞINIKLIĞI AYARLARI ---
YAW_RIGHT_THRESH = 67       # Aynalanmış görüntüde negatif yaw: sürücünün sağı.
YAW_LEFT_THRESH = 72       # Kişisel nötr baş pozisyonundan sola dönüş eşiği.
PITCH_DOWN_THRESH = 14       # Baş aşağı eğimi için eşik (pozitif pitch).
PITCH_UP_THRESH = 35         # Yana dönüş kaynaklı pitch sapması erken uyarı vermesin.
GAZE_HORIZONTAL_TOLERANCE = 0.20  # Kişiye özel bakış merkezinden izin verilen yatay sapma
GAZE_VERTICAL_TOLERANCE = 0.28    # Kişiye özel bakış merkezinden izin verilen dikey sapma
DISTRACTION_HISTORY_DELAY_SEC = 0.3  # Kısa yanlış tetiklemeleri geçmişe yazma.

# --- KALİBRASYON AYARLARI ---
USE_CALIBRATION = True    # Kişiye özel otomatik kalibrasyonu aç
CALIB_FRAMES = 60         # Kalibrasyon için kaç kare ölçülsün (~2 saniye)
CALIB_RATIO = 0.75        # Eşik = normal açık göz değeri x 0.75
CALIB_MIN_EAR = 0.16      # Kapalı gözlerin kalibrasyon örneği olmasını engeller

# --- AĞIZ / ESNEME AYARLARI ---
MOUTH_AR_THRESH = 0.35    # Esneme sınırı
YAWN_OPEN_SEC = 0.4       # Model/MAR esneme tespiti bu kadar sürerse uyarı ver

# --- MEDIAPIPE GÜVENİLİRLİK AYARLARI ---
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
HAND_DETECTION_CONFIDENCE = 0.5
HAND_TRACKING_CONFIDENCE = 0.5

# --- EĞİTİLMİŞ GÖZ MODELİ ---
USE_EYE_CLASSIFIER = False  # Live cropte yanlış kapalı tahmini; EAR tabanlı karar kullan.
EYE_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "eye_state_svm.yml")
USE_MRL_EYE_CLASSIFIER = False  # Opt-in: MRL modelini canlı webcam ile ayrıca doğrula.
MRL_EYE_MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models", "experiments", "mrl_eye_state_svm_histgb.joblib",
)
MRL_EYE_CROP_SCALE = 1.2  # Göz çevresini, MRL veri kümesindeki kırpımlara yakın tut.
USE_MOUTH_CLASSIFIER = True
MOUTH_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "mouth_state_svm.yml")
PHONE_DETECTOR_MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models", "phone_detection", "efficientdet_lite0.tflite",
)
PHONE_DETECTOR_MIN_CONFIDENCE = 0.45

# --- KAMERA AYARI ---
CAMERA_INDEX = 0          # Son kamera testinde 0 indeksi yerleşik web kamerayı gösterdi.
AUTO_DETECT_CAMERA = True  # Sanal kameralar gerçek dizüstü kamera akışını engelleyebildiği için otomatik ara.
