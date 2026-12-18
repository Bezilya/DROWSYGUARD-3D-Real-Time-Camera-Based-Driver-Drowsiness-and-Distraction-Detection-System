# Driver Monitoring Graduation Project

## Project layout

- `app/` contains the live application code: camera/dashboard (`main.py`),
  interface (`UI.py`), settings (`config.py`), shared functions (`utils.py`),
  and phone detection (`phone_detector.py`).
- `tools/` contains model-training and experiment code (`train_model.py`).
- `models/` contains trained models and experiment results.
- `train/`, `mrlEyes_2018_01/`, and `UTA-RLDD Face Cropped Video/` are input
  datasets and are kept separate from the source code.
- The root-level `main.py` and `train_model.py` are small launchers. Keep using
  the commands below; they forward to the organized source files.

## Datasets (not included in this repository)

The datasets are not stored in this repository because of their size and
because their licensing and attribution terms are set by each provider.

- **To only run the webcam application** (`python3 main.py`), you do not need
  any dataset. The trained eye, mouth, and phone-detection models are already in
  `models/`.
- **To re-train a model or repeat an experiment**, download the matching dataset
  yourself and place it in the project root with exactly the folder name shown
  below. The training commands only read these existing folders; they do not
  download anything, and they fail if the folder is missing.

| Folder name | Used by | Where to download |
|---|---|---|
| `train/` (with `Closed/`, `Open/`, `yawn/`, `no_yawn/`) | `python3 train_model.py` | [Drowsiness Dataset (Kaggle)](https://www.kaggle.com/datasets/dheerajperumandla/drowsiness-dataset) |
| `mrlEyes_2018_01/` | `python3 train_model.py --mrl-eyes` | [MRL Eye Dataset](https://mrl.cs.vsb.cz/eyedataset/) |
| `UTA-RLDD Face Cropped Video/` | `python3 train_model.py --uta-videos` | [UTA-RLDD Face Cropped Video (Kaggle)](https://www.kaggle.com/datasets/mathiasviborg/uta-rldd-videos-croppedby-faces) |

Steps:

1. Download the dataset from the link above.
2. Extract it and put the folder in the project root with the exact name from
   the table.
3. Run the matching command from the sections below.

The large experiment models (`models/experiments/*.joblib`) are not included
either; the commands below re-create them. Please check each provider's terms
before redistributing any dataset, and cite the datasets when you use them.

## Train the image models

From this folder, run:

```bash
python3 train_model.py
```

The script reads the labeled images in `train/` without changing them:

- `Closed/` and `Open/` train the eye-state classifier.
- `no_yawn/` and `yawn/` train the mouth-state classifier. MediaPipe locates the
  mouth in each image; images where no face can be detected are reported and
  skipped.

Both models use a fixed, stratified 75/25 train/test split. The script reports
accuracy, precision, recall, and F1, and saves the trained models and JSON
reports under `models/`. These scores measure performance on this image set;
they are not a substitute for testing on separate drivers and live camera
footage.

## Run the reversible MRL eye-model experiment

The downloaded MRL eye images can be tested without replacing either existing
model. Run:

```bash
python3 train_model.py --mrl-eyes
```

This mode trains only an eye-state model, uses a participant-disjoint 75/25
split for evaluation, and saves the model and metrics under
`models/experiments/`. The source images remain unchanged. The experiment does
not enable the linear SVM in the webcam app. Its OpenCV model can be selected
separately with `USE_EYE_CLASSIFIER = True` and `EYE_MODEL_PATH` in
`app/config.py`.
Compare its held-out participant metrics and test it on live footage before
opting in.

The earlier linear SVM participant-disjoint run achieved 76.1% accuracy,
below the project's 80% minimum target. Its detailed metrics are in
`models/experiments/mrl_eye_state_svm.json`.

To test a different model family with grouped cross-validation, run:

```bash
python3 train_model.py --mrl-eyes --alternative-method
```

This evaluates a HistGradientBoosting classifier across participant-separated
folds and writes a separate `.joblib` model and report. It does not replace the
OpenCV baseline or enable a model in the app.

On five-fold participant GroupKFold, HistGradientBoosting reached 87.7%
accuracy versus 70.6% for the linear SVM on the same folds. This is a
participant-separated dataset result, not a live-camera accuracy guarantee.

The MRL HistGradientBoosting model can be selected for webcam inference without
retraining. In `app/config.py`, set `USE_MRL_EYE_CLASSIFIER = True` and leave
`USE_EYE_CLASSIFIER = False`. The model loads from
`models/experiments/mrl_eye_state_svm_histgb.joblib`; if it is missing or
incompatible, startup reports an error instead of silently switching models.
This `.joblib` file is not included in the repository, so run
`python3 train_model.py --mrl-eyes --alternative-method` first to create it.
The webcam eye crops use the same HOG feature extraction as training. Closed-eye
decisions are still fused with calibrated EAR to avoid relying on the image
model alone. To return to the existing EAR-only live detection, set
`USE_MRL_EYE_CLASSIFIER = False` again.

The MRL images are pre-cropped dataset images, so webcam crops can differ in
lighting, scale, and camera angle. Keep the model disabled until you test the
live camera with both open and closed eyes; the 87.7% grouped-CV score does not
validate webcam behavior.

The `UTA-RLDD Face Cropped Video` download is a separate, video-level
non-drowsy/drowsy dataset (its dataset page identifies the two classes and
notes that subject 42 has no drowsy clips).
Its videos should be used for a separate temporal drowsiness experiment, not
relabeled as individual open/closed-eye images. The UTA videos are not modified
or included in this MRL eye-model experiment.

To run that isolated experiment, use:

```bash
python3 train_model.py --uta-videos
```

It scans all duration folders (`len5`, `len10`, `len20`, `len30`, and `len60`),
samples each clip at 1 frame per second, and summarizes the eye- and
mouth-opening sequences. These folders contain alternate cuts, so clips from
the same participant are kept together in the subject-disjoint validation
split. The model and report are saved separately under
`models/experiments/uta_rldd_video_all_lengths_svm.*`; the earlier
`uta_rldd_video_svm.*` results are from the previous `len60`-only experiment.
It does not change the webcam application or the downloaded videos. This is a
video-level research experiment, not an approved live detector. The previous
`len60`-only subject-disjoint evaluation reached 71.0% accuracy, below the
80% minimum target. The all-lengths run processed 28,129 clips and skipped 7
clips with too few detected face measurements; its subject-disjoint accuracy
was 63.6%, also below the 80% target. The all-lengths model is therefore not
recommended for live use. Detailed counts and metrics are in its JSON report.

Alternative UTA methods can be compared at 5 samples per second with:

```bash
python3 train_model.py --uta-videos --alternative-method --uta-sample-hz 5
```

It compares HistGradientBoosting, ExtraTrees, and RBF-SVM on the same
participant-separated folds, storing each model and report separately. The
all-lengths alternatives were also evaluated at the default 1 sample per
second: RBF-SVM reached 63.7%, HistGradientBoosting 61.4%, and ExtraTrees
60.2% with five-fold GroupKFold by participant. All are below the 80% target.
These are video-level temporal models, not frame-level eye classifiers, and
none are loaded by the live app. The UTA models remain research-only.

## Run the webcam application

Training is optional: the trained models are already included in `models/`.
Run:

```bash
python3 main.py
```

Camera selection scans the available OpenCV camera indexes and accepts only a
stream where a face is detected. This avoids selecting animated ManyCam/OBS
placeholders just because they are changing. Close ManyCam/OBS and look toward
the laptop camera before starting; if no face is found, the app reports an
error instead of opening a misleading virtual-camera feed.

The dashboard uses the trained eye and mouth models when their model files are
available. If a model is missing or disabled in `app/config.py`, the corresponding
existing EAR- or MAR-based detector remains available.

## Audio alerts

The audio alerts are stored in `assets/audio/`. Install pygame if it is not
already available:

```bash
python3 -m pip install pygame
```

By default, each new yawn plays `esneme.mp3`, the start of a drowsiness warning
plays `uyku.mp3`, and the start of a distraction warning plays `dikkat.mp3`.
Audio is played on a background thread and alarms are serialized, so playback
does not block camera processing or overlap. Repeated frames for an ongoing
warning do not retrigger its sound. The attention alert plays when a distraction
warning begins or a hand first appears in the camera view.
The sleep alarm repeats after each playback while the sleepy state remains active.

Audio defaults to stereo. Set `AUDIO_MODE` in `app/config.py` to `"mono"` or
`"stereo"`; mono sends the same level to both output channels. In stereo mode, set `AUDIO_PAN` to
`"left"`, `"center"`, or `"right"`. Stereo uses equal-power panning, with the
same total signal power at each position. The `AudioAlertPlayer.play()` method
also accepts `mode` and `pan` arguments for per-alert positioning.

The trained yawn model and geometric MAR check must both indicate an open mouth
when the model is enabled. This avoids a model-only false alarm when the mouth
is visibly closed. If the model is unavailable, MAR remains the geometric
detector. A positive yawn decision must persist for `YAWN_OPEN_SEC` before the
dashboard shows the alert. A positive mouth-model prediction still suppresses
the early partial-eye-closure warning during a possible yawn, while sustained
full eye closure remains an alert.

The live camera also detects up to two hands with MediaPipe Hands. Detected
hand landmarks are drawn over the video, and the dashboard displays
`HAND DETECTED`.

The live eye state uses calibrated EAR by default. The experimental MRL
HistGradientBoosting model can be opted into through `USE_MRL_EYE_CLASSIFIER`;
its predictions are combined with the EAR decision and it must be validated
against the actual webcam before being used.

At startup, keep your eyes open and look straight at the camera during
calibration. The distraction warning appears immediately when the head turns at
least 60 degrees right or 75 degrees left from the driver's calibrated neutral pose. Turns below that
threshold, including routine mirror checks, do not trigger the
`LOOK AT THE ROAD` warning. Looking down with the eyes also triggers that
warning. The warning triggers when the head tilts at least 14 degrees down or
25 degrees up from the calibrated pitch. A MediaPipe EfficientDet Lite0 COCO detector also displays
`PUT PHONE AWAY` when it visually detects a cell phone (including phones
classified as `remote`) above the configured confidence threshold. Its model file is
`models/phone_detection/efficientdet_lite0.tflite` (downloaded from the official
MediaPipe model-hosting endpoint). It can miss small, occluded, or poorly lit
phones and is not a safety-certified detector.
Yaw is extracted directly from the rotation matrix so left and right turns are
measured symmetrically. Early eye closure is compared with 84% of the calibrated
open-eye EAR and triggers only after 0.5 seconds of sustained partial closure,
so a short blink does not show the
drowsiness alert. During a
possible yawn the partial-closure warning is suppressed; sustained full eye
closure still triggers the sleep alert.
Press `r` to recalibrate if you change your seat or camera position.

The dashboard statistics show the total blink count, phone-glance episodes,
PERCLOS, and yawn count. A phone glance is counted when a detected phone is
visible; gaze classification is not required. Repeated frames while the same
phone remains visible count once, and a new episode is counted after the phone
has disappeared for one second. This counter is independent from the road-look
warning; when both conditions happen, `LOOK AT THE ROAD` is shown. Counts stay
for the full camera session, including when recalibrating. `TIME` in the footer shows camera-session
duration as hours and minutes. PERCLOS is the percentage of the recent
90-second observation window for which the eyes were classified as closed; it
is not a total sleep score.

Sleep and yawn alerts are recorded once when they start. The distraction alert
appears immediately, but it is added to `logs/uyari_gecmisi.csv` only if the
distraction signal remains active for 0.3 seconds; brief detections are omitted
from the history. The record includes its local timestamp, elapsed session
time, and detected cause. Dates and times use the readable `30.11.2026 12:31:23`
format without the ISO timezone suffix. The CSV keeps alert type and trigger
cause in separate columns, uses clear Turkish column names, and is written with
a UTF-8 BOM for spreadsheet compatibility. Trigger causes are written in uppercase for easier
scanning; the separate measurement column contains only the signed angle
(for example, `+17°`), since the cause column identifies pitch or yaw. Each app
session is separated by a blank row so people can quickly distinguish one run
from another. This is the
single alert history file; CSV does not store
spreadsheet formatting or column widths, so visual emphasis is limited to the
text itself. Existing rows are preserved when the CSV schema is upgraded. When
the app closes, a summary dialog shows the counts and the five most recent
recorded alerts.

Brief open-eye classification spikes shorter than 0.25 seconds are ignored in
the PERCLOS calculation. The PERCLOS window is 40 seconds; reaching 86% while
the eyes are detected closed starts a 5-second emergency-call countdown.
Keeping your face visible with your eyes open for 1 second cancels it; brief
open-eye detections do not stop the countdown. After the call screen has been
opened, keeping the eyes open for 1 second clears the dashboard call status.
If tracking is lost during the countdown, it continues.
At zero, macOS opens the configured
`tel:112` call screen; the phone and macOS calling/Continuity setup must support
this. Opening the call screen does not guarantee that a call was placed: the
connected phone or calling app may still require confirmation. Test this flow
without placing an emergency call, and do not rely on the app as a certified
emergency or drowsiness-detection system. The threshold, countdown, and number
are configurable in `app/config.py`.
