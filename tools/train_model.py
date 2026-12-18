import argparse
import json
import random
from pathlib import Path

import cv2
import mediapipe.python.solutions.face_mesh as mp_face_mesh
import numpy as np

from app import utils


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
EYE_CLASSES = (("Closed", 0), ("Open", 1))
MOUTH_CLASSES = (("no_yawn", 0), ("yawn", 1))
MOUTH_LANDMARKS = (61, 291, 13, 14, 78, 308)
LEFT_EYE_LANDMARKS = (362, 385, 387, 263, 373, 380)
RIGHT_EYE_LANDMARKS = (33, 160, 158, 133, 153, 144)
UTA_MOUTH_LANDMARKS = (13, 14, 78, 308)
UTA_FRAME_SAMPLE_HZ = 1.0


def image_files(directory):
    return sorted(
        path
        for path in Path(directory).rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def eye_features(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Görüntü okunamadı: {image_path}")
    return utils.extract_eye_features(image)[0]


def mouth_features(image_path, face_mesh):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Görüntü okunamadı: {image_path}")
    height, width = image.shape[:2]
    results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if not results.multi_face_landmarks:
        return None
    face = results.multi_face_landmarks[0]
    points = np.asarray(
        [
            (face.landmark[index].x * width, face.landmark[index].y * height)
            for index in MOUTH_LANDMARKS
        ],
        dtype=np.float64,
    )
    crop = utils.crop_landmarks(image, points, scale=2.0)
    return utils.extract_eye_features(crop)[0]


def load_image_set(root, classes, feature_loader, face_mesh=None):
    features = []
    labels = []
    counts = {}
    skipped = {}
    for class_name, label in classes:
        directory = Path(root) / class_name
        paths = image_files(directory)
        if not paths:
            raise FileNotFoundError(f"Eğitim görüntüleri bulunamadı: {directory}")
        skipped_paths = []
        for index, path in enumerate(paths, start=1):
            feature = (
                feature_loader(path)
                if face_mesh is None
                else feature_loader(path, face_mesh)
            )
            if feature is None:
                skipped_paths.append(path.name)
            else:
                features.append(feature)
                labels.append(label)
            if index % 500 == 0:
                print(f"[INFO] {class_name}: {index}/{len(paths)} görüntü işlendi")
        counts[class_name] = {"loaded": len(paths) - len(skipped_paths),
                              "skipped_no_face": len(skipped_paths)}
        skipped[class_name] = skipped_paths[:10]
        print(
            f"[INFO] {class_name}: {counts[class_name]['loaded']} görüntü yüklendi; "
            f"{len(skipped_paths)} tanesi yüz algılanamadığı için atlandı"
        )
        if skipped_paths:
            print(f"[INFO] Atlanan görüntü örnekleri: {', '.join(skipped_paths[:5])}")
    if not features:
        raise RuntimeError(f"Kullanılabilir eğitim görüntüsü bulunamadı: {root}")
    if len(set(labels)) != 2:
        raise RuntimeError(f"Görüntü denetiminden sonra iki sınıf da bulunmalıdır: {root}")
    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(labels, dtype=np.int32),
        counts,
        skipped,
    )


def load_mrl_eye_set(root):
    features = []
    labels = []
    subjects = []
    paths = image_files(root)
    if not paths:
        raise FileNotFoundError(f"MRL göz verileri bulunamadı: {root}")

    for index, path in enumerate(paths, start=1):
        parts = path.stem.split("_")
        if len(parts) < 5 or parts[4] not in {"0", "1"}:
            raise ValueError(f"Dosya adındaki MRL görüntü etiketi geçersiz: {path.name}")
        subject = parts[0]
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError(f"MRL görüntüsü okunamadı: {path}")
        features.append(utils.extract_eye_features(image)[0])
        labels.append(int(parts[4]))
        subjects.append(subject)
        if index % 5000 == 0:
            print(f"[INFO] MRL: {index}/{len(paths)} görüntü işlendi")

    if len(set(labels)) != 2:
        raise RuntimeError("MRL veri kümesi açık ve kapalı göz örnekleri içermelidir.")
    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(labels, dtype=np.int32),
        np.asarray(subjects),
    )


def stratified_split(labels, test_fraction=0.25, seed=42):
    rng = random.Random(seed)
    train_indices = []
    test_indices = []
    for label in sorted(set(labels.tolist())):
        indices = np.flatnonzero(labels == label).tolist()
        rng.shuffle(indices)
        test_count = max(1, round(len(indices) * test_fraction))
        test_indices.extend(indices[:test_count])
        train_indices.extend(indices[test_count:])
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    return np.asarray(train_indices), np.asarray(test_indices)


def grouped_subject_split(subjects, labels, test_fraction=0.25, seed=42):
    unique_subjects = sorted(set(subjects.tolist()))
    if len(unique_subjects) < 4:
        raise ValueError("Kişiler birbirinden ayrılmış bir test için en az 4 kişi gerekir.")
    test_count = max(1, round(len(unique_subjects) * test_fraction))
    rng = random.Random(seed)
    for _ in range(1000):
        shuffled = unique_subjects.copy()
        rng.shuffle(shuffled)
        test_subjects = set(shuffled[:test_count])
        test_indices = np.flatnonzero(np.isin(subjects, list(test_subjects)))
        train_indices = np.flatnonzero(~np.isin(subjects, list(test_subjects)))
        if (
            len(set(labels[train_indices].tolist())) == 2
            and len(set(labels[test_indices].tolist())) == 2
        ):
            return train_indices, test_indices, sorted(test_subjects)
    raise RuntimeError(
        "Eğitim ve test kümelerinde iki göz sınıfını da içeren, kişilere göre ayrılmış bir MRL bölmesi bulunamadı."
    )


def train_svm(features, labels):
    classifier = cv2.ml.SVM_create()
    classifier.setType(cv2.ml.SVM_C_SVC)
    classifier.setKernel(cv2.ml.SVM_LINEAR)
    classifier.setC(2.0)
    classifier.setTermCriteria(
        (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 10000, 1e-6)
    )
    if not classifier.train(features, cv2.ml.ROW_SAMPLE, labels.reshape(-1, 1)):
        raise RuntimeError("OpenCV görüntü sınıflandırıcısını eğitemedi.")
    return classifier


def evaluate(classifier, features, labels):
    _, predicted = classifier.predict(features)
    predicted = predicted.reshape(-1).astype(np.int32)
    return evaluate_predictions(predicted, labels)


def evaluate_predictions(predicted, labels):
    predicted = np.asarray(predicted, dtype=np.int32).reshape(-1)
    accuracy = float(np.mean(predicted == labels))
    per_class = {}
    for label, name in ((0, "negative"), (1, "positive")):
        true_positive = int(np.sum((predicted == label) & (labels == label)))
        false_positive = int(np.sum((predicted == label) & (labels != label)))
        false_negative = int(np.sum((predicted != label) & (labels == label)))
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(np.sum(labels == label)),
        }
    return {"accuracy": accuracy, "classes": per_class}


def train_hist_gradient_boosting(features, labels, subjects, output_path, metadata):
    from joblib import dump
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold

    fold_count = min(5, len(set(subjects.tolist())))
    if fold_count < 3:
        raise ValueError("Gruplu çapraz doğrulama için en az 3 kişi gerekir.")
    splitter = GroupKFold(n_splits=fold_count)
    predictions = np.full(labels.shape, -1, dtype=np.int32)
    for fold, (train_indices, test_indices) in enumerate(
        splitter.split(features, labels, groups=subjects), start=1
    ):
        classifier = HistGradientBoostingClassifier(
            learning_rate=0.1,
            max_iter=100,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42,
        )
        classifier.fit(features[train_indices], labels[train_indices])
        predictions[test_indices] = classifier.predict(features[test_indices])
        print(f"[INFO] HistGradientBoosting: {fold}/{fold_count} katman değerlendirildi")

    if np.any(predictions < 0):
        raise RuntimeError("Gruplu çapraz doğrulama tüm örnekleri değerlendiremedi.")
    metrics = evaluate_predictions(predictions, labels)
    final_model = HistGradientBoostingClassifier(
        learning_rate=0.1,
        max_iter=100,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42,
    )
    final_model.fit(features, labels)

    model_path = output_path.with_name(f"{output_path.stem}_histgb.joblib")
    report_path = model_path.with_suffix(".json")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    dump(final_model, model_path)
    metadata.update(
        {
            "model": "scikit-learn HistGradientBoostingClassifier",
            "cross_validation": f"{fold_count}-fold GroupKFold by participant",
            "test_metrics": metrics,
            "deployment_recommendation": (
                "not recommended: grouped cross-validation accuracy is below 80%"
                if metrics["accuracy"] < 0.80
                else "research only; requires runtime integration and live-camera validation"
            ),
        }
    )
    report_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[RESULT] HistGradientBoosting grouped accuracy: {metrics['accuracy']:.3f}")
    for label, result in metrics["classes"].items():
        print(
            f"[RESULT] HistGradientBoosting {label}: "
            f"precision={result['precision']:.3f}, recall={result['recall']:.3f}, "
            f"F1={result['f1']:.3f}, n={result['support']}"
        )
    print(f"[INFO] Alternatif model kaydedildi: {model_path}")
    return metrics


def evaluate_grouped_linear_svm(features, labels, subjects):
    from sklearn.model_selection import GroupKFold

    fold_count = min(5, len(set(subjects.tolist())))
    if fold_count < 3:
        raise ValueError("Gruplu çapraz doğrulama için en az 3 kişi gerekir.")
    predictions = np.full(labels.shape, -1, dtype=np.int32)
    splitter = GroupKFold(n_splits=fold_count)
    for fold, (train_indices, test_indices) in enumerate(
        splitter.split(features, labels, groups=subjects), start=1
    ):
        classifier = train_svm(features[train_indices], labels[train_indices])
        _, fold_predictions = classifier.predict(features[test_indices])
        predictions[test_indices] = fold_predictions.reshape(-1).astype(np.int32)
        print(f"[INFO] Linear-SVM: {fold}/{fold_count} katman değerlendirildi")
    if np.any(predictions < 0):
        raise RuntimeError("Doğrusal SVM çapraz doğrulaması tüm görüntüleri değerlendiremedi.")
    return evaluate_predictions(predictions, labels), fold_count


def train_uta_candidate_suite(features, labels, subjects, output_path, metadata):
    from joblib import dump
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    candidates = {
        "histgb": lambda: HistGradientBoostingClassifier(
            learning_rate=0.1,
            max_iter=100,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42,
        ),
        "extra_trees": lambda: ExtraTreesClassifier(
            n_estimators=300,
            max_features=0.8,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        ),
        "rbf_svm": lambda: make_pipeline(
            StandardScaler(),
            SVC(C=2.0, gamma="scale", class_weight="balanced"),
        ),
    }
    fold_count = min(5, len(set(subjects.tolist())))
    if fold_count < 3:
        raise ValueError("Gruplu çapraz doğrulama için en az 3 kişi gerekir.")
    folds = list(
        GroupKFold(n_splits=fold_count).split(features, labels, groups=subjects)
    )

    all_metrics = {}
    for candidate_name, factory in candidates.items():
        predictions = np.full(labels.shape, -1, dtype=np.int32)
        for fold, (train_indices, test_indices) in enumerate(folds, start=1):
            classifier = factory()
            classifier.fit(features[train_indices], labels[train_indices])
            predictions[test_indices] = classifier.predict(features[test_indices])
            print(
                f"[INFO] UTA {candidate_name}: "
                f"{fold}/{fold_count} katman değerlendirildi"
            )
        if np.any(predictions < 0):
            raise RuntimeError(
                f"{candidate_name} tüm UTA videolarını değerlendiremedi."
            )

        metrics = evaluate_predictions(predictions, labels)
        final_model = factory()
        final_model.fit(features, labels)
        model_path = output_path.with_name(
            f"{output_path.stem}_{candidate_name}.joblib"
        )
        model_path.parent.mkdir(parents=True, exist_ok=True)
        dump(final_model, model_path)
        report = dict(metadata)
        report.update(
            {
                "model": candidate_name,
                "cross_validation": f"{fold_count}-fold GroupKFold by participant",
                "test_metrics": metrics,
                "deployment_recommendation": (
                    "not recommended: grouped cross-validation accuracy is below 80%"
                    if metrics["accuracy"] < 0.80
                    else "research only; requires independent validation and live-video integration"
                ),
            }
        )
        model_path.with_suffix(".json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        all_metrics[candidate_name] = metrics
        print(
            f"[RESULT] UTA {candidate_name} grouped accuracy: "
            f"{metrics['accuracy']:.3f}"
        )
        for label, result in metrics["classes"].items():
            print(
                f"[RESULT] UTA {candidate_name} {label}: "
                f"precision={result['precision']:.3f}, "
                f"recall={result['recall']:.3f}, F1={result['f1']:.3f}, "
                f"n={result['support']}"
            )
        print(f"[INFO] UTA-{candidate_name} modeli kaydedildi: {model_path}")
    return all_metrics


def train_and_save(name, root, classes, feature_loader, output_path, face_mesh=None):
    features, labels, counts, skipped = load_image_set(
        root, classes, feature_loader, face_mesh
    )
    train_indices, test_indices = stratified_split(labels)
    classifier = train_svm(features[train_indices], labels[train_indices])
    metrics = evaluate(classifier, features[test_indices], labels[test_indices])
    if metrics["accuracy"] < 0.80:
        raise RuntimeError(
            f"{name} modeli kaydedilmedi: doğrulama doğruluğu "
            f"{metrics['accuracy']:.1%} ile asgari %80 sınırının altında."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    classifier.save(str(output_path))
    metadata = {
        "model": "OpenCV linear SVM with 32x32 HOG features",
        "dataset": str(root),
        "classes": {class_name: label for class_name, label in classes},
        "image_counts": counts,
        "skipped_examples": skipped,
        "split": "stratified random split, 75% train / 25% test, seed 42",
        "test_metrics": metrics,
    }
    output_path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"[RESULT] {name} validation accuracy: {metrics['accuracy']:.3f}")
    for label, result in metrics["classes"].items():
        print(
            f"[RESULT] {name} {label}: precision={result['precision']:.3f}, "
            f"recall={result['recall']:.3f}, F1={result['f1']:.3f}, "
            f"n={result['support']}"
        )
    print(f"[INFO] {name} modeli kaydedildi: {output_path}")
    return metrics


def train_mrl_experiment(root, output_path, alternative_method=False):
    features, labels, subjects = load_mrl_eye_set(root)
    if alternative_method:
        metadata = {
            "dataset": str(root),
            "label_source": "fifth underscore-separated filename field; 0=closed, 1=open",
            "images": int(len(labels)),
            "subjects": int(len(set(subjects.tolist()))),
            "feature_extractor": "32x32 HOG",
            "participants": sorted(set(subjects.tolist())),
        }
        histgb_metrics = train_hist_gradient_boosting(
            features,
            labels,
            subjects,
            output_path,
            dict(metadata),
        )
        linear_metrics, fold_count = evaluate_grouped_linear_svm(
            features, labels, subjects
        )
        report = dict(metadata)
        report.update(
            {
                "model": "OpenCV linear SVM with 32x32 HOG features",
                "cross_validation": f"{fold_count}-fold GroupKFold by participant",
                "test_metrics": linear_metrics,
                "deployment_recommendation": (
                    "not recommended: grouped cross-validation accuracy is below 80%"
                    if linear_metrics["accuracy"] < 0.80
                    else "requires live-camera testing before use"
                ),
            }
        )
        output_path.with_name(
            f"{output_path.stem}_linear_groupcv.json"
        ).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[RESULT] Linear-SVM grouped accuracy: {linear_metrics['accuracy']:.3f}")
        print(
            "[RESULT] Group-CV comparison: "
            f"linear SVM={linear_metrics['accuracy']:.3f}, "
            f"HistGradientBoosting={histgb_metrics['accuracy']:.3f}"
        )
        return {"linear_svm": linear_metrics, "histgb": histgb_metrics}
    train_indices, test_indices, test_subjects = grouped_subject_split(subjects, labels)
    evaluation_model = train_svm(features[train_indices], labels[train_indices])
    metrics = evaluate(
        evaluation_model, features[test_indices], labels[test_indices]
    )
    final_model = train_svm(features, labels)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    final_model.save(str(output_path))
    metadata = {
        "model": "OpenCV linear SVM with 32x32 HOG features",
        "dataset": str(root),
        "label_source": "fifth underscore-separated filename field; 0=closed, 1=open",
        "images": int(len(labels)),
        "subjects": int(len(set(subjects.tolist()))),
        "test_subjects": test_subjects,
        "train_subjects": sorted(set(subjects.tolist()) - set(test_subjects)),
        "split": "subject-disjoint 75/25 split, seed 42",
        "test_metrics": metrics,
        "deployment_recommendation": (
            "not recommended: subject-disjoint accuracy is below 80%"
            if metrics["accuracy"] < 0.80
            else "requires live-camera testing before use"
        ),
    }
    output_path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"[RESULT] MRL subject-disjoint validation accuracy: {metrics['accuracy']:.3f}")
    if metrics["accuracy"] < 0.80:
        print(
            "[UYARI] MRL modeli canlı algılama için önerilmiyor "
            "(asgari hedef: birbirinden ayrı kişilerde %80 doğruluk)."
        )
    for label, result in metrics["classes"].items():
        print(
            f"[RESULT] MRL {label}: precision={result['precision']:.3f}, "
            f"recall={result['recall']:.3f}, F1={result['f1']:.3f}, "
            f"n={result['support']}"
        )
    print(f"[INFO] Deney modeli kaydedildi: {output_path}")
    return metrics


def face_landmarks(face, indices, width, height):
    return np.asarray(
        [
            (face.landmark[index].x * width, face.landmark[index].y * height)
            for index in indices
        ],
        dtype=np.float64,
    )


def sequence_summary(values, times, threshold, below_threshold):
    values = np.asarray(values, dtype=np.float64)
    states = values < threshold if below_threshold else values > threshold
    normalized_times = (times - times[0]) / max(times[-1] - times[0], 1e-6)
    longest_state_run = 0
    current_run = 0
    for state in states:
        current_run = current_run + 1 if state else 0
        longest_state_run = max(longest_state_run, current_run)
    slope = float(np.polyfit(normalized_times, values, 1)[0]) if len(values) > 1 else 0.0
    transitions = int(np.count_nonzero(states[1:] != states[:-1]))
    return [
        float(np.mean(values)),
        float(np.std(values)),
        *np.percentile(values, [10, 25, 50, 75, 90]).astype(float).tolist(),
        float(np.mean(states)),
        transitions / max(1, len(states) - 1),
        longest_state_run / max(1, len(states)),
        slope,
    ]


def uta_video_features(path, face_mesh, sample_hz=UTA_FRAME_SAMPLE_HZ):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"UTA videosu açılamadı: {path}")

    if not np.isfinite(sample_hz) or sample_hz <= 0:
        capture.release()
        raise ValueError("UTA örnekleme hızı sıfırdan büyük olmalıdır.")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(fps) or fps <= 0 or frame_count <= 0:
        capture.release()
        raise RuntimeError(f"UTA videosunun FPS/kare sayısı geçersiz: {path}")

    sample_stride = max(1, round(fps / sample_hz))
    expected_samples = max(1, int(np.ceil(frame_count / sample_stride)))
    eye_ratios = []
    mouth_ratios = []
    times = []
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % sample_stride == 0:
                height, width = frame.shape[:2]
                result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if result.multi_face_landmarks:
                    face = result.multi_face_landmarks[0]
                    left_eye = face_landmarks(
                        face, LEFT_EYE_LANDMARKS, width, height
                    )
                    right_eye = face_landmarks(
                        face, RIGHT_EYE_LANDMARKS, width, height
                    )
                    mouth = face_landmarks(
                        face, UTA_MOUTH_LANDMARKS, width, height
                    )
                    eye_ratios.append(
                        (utils.calculate_ear(left_eye) + utils.calculate_ear(right_eye))
                        / 2.0
                    )
                    mouth_ratios.append(utils.calculate_mar(mouth))
                    times.append(frame_index / fps)
            frame_index += 1
    finally:
        capture.release()

    if len(eye_ratios) < 3:
        return None

    features = [
        *sequence_summary(eye_ratios, np.asarray(times), 0.22, True),
        *sequence_summary(mouth_ratios, np.asarray(times), 0.35, False),
        len(eye_ratios) / expected_samples,
    ]
    feature_array = np.asarray(features, dtype=np.float32)
    if not np.all(np.isfinite(feature_array)):
        raise RuntimeError(f"UTA videosu geçersiz dizi özellikleri üretti: {path}")
    return feature_array


def load_uta_video_set(root, sample_hz=UTA_FRAME_SAMPLE_HZ):
    dataset_root = Path(root)
    duration_roots = sorted(
        (
            path
            for path in dataset_root.iterdir()
            if path.is_dir()
            and path.name.startswith("len")
            and path.name[3:].isdigit()
        ),
        key=lambda path: int(path.name[3:]),
    )
    if not duration_roots:
        raise FileNotFoundError(f"{dataset_root} altında UTA süre kategorisi bulunamadı.")

    paths_by_duration = {
        duration_root.name: sorted(duration_root.rglob("*.mp4"))
        for duration_root in duration_roots
    }
    videos = [
        (duration, path)
        for duration, duration_paths in paths_by_duration.items()
        for path in duration_paths
    ]
    if not videos:
        raise FileNotFoundError(f"{dataset_root} altında UTA videosu bulunamadı.")

    features = []
    labels = []
    subjects = []
    counts = {
        "loaded": 0,
        "skipped_too_few_faces": 0,
        "by_duration": {
            duration: {
                "found": len(duration_paths),
                "loaded": 0,
                "skipped_too_few_faces": 0,
            }
            for duration, duration_paths in paths_by_duration.items()
        },
    }
    skipped_examples = []
    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:
        for index, (duration, path) in enumerate(videos, start=1):
            label_name = path.parent.name
            subject = path.parent.parent.name
            if label_name not in {"0", "10"} or not subject:
                raise ValueError(f"Beklenmeyen UTA klasör yapısı: {path}")
            feature = uta_video_features(path, face_mesh, sample_hz)
            if feature is None:
                counts["skipped_too_few_faces"] += 1
                skipped_examples.append(str(path))
            else:
                features.append(feature)
                labels.append(0 if label_name == "0" else 1)
                subjects.append(subject)
                counts["loaded"] += 1
                counts["by_duration"][duration]["loaded"] += 1
            if feature is None:
                counts["by_duration"][duration]["skipped_too_few_faces"] += 1
            if index % 100 == 0:
                print(f"[INFO] Tüm UTA süreleri: {index}/{len(videos)} video değerlendirildi")

    if len(set(labels)) != 2:
        raise RuntimeError("UTA veri kümesi uykulu ve uykusuz sınıflarından videolar içermelidir.")
    print(
        f"[INFO] Tüm UTA süreleri: {counts['loaded']} video yüklendi; "
        f"{counts['skipped_too_few_faces']} video 3'ten az yüz ölçümü içerdiği için atlandı"
    )
    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(labels, dtype=np.int32),
        np.asarray(subjects),
        counts,
        skipped_examples[:10],
    )


def train_uta_experiment(
    root, output_path, alternative_method=False, sample_hz=UTA_FRAME_SAMPLE_HZ
):
    features, labels, subjects, counts, skipped = load_uta_video_set(
        root, sample_hz
    )
    if alternative_method:
        return train_uta_candidate_suite(
            features,
            labels,
            subjects,
            output_path,
            {
                "dataset": str(root),
                "source": "UTA-RLDD Videos Cropped By Faces; all duration folders",
                "label_source": "video parent directory; 0=non-drowsy, 10=drowsy",
                "frame_sampling_hz": sample_hz,
                "video_counts": counts,
                "skipped_examples": skipped,
                "subjects": int(len(set(subjects.tolist()))),
                "participants": sorted(set(subjects.tolist())),
                "feature_names": [
                    "mean",
                    "std",
                    "p10",
                    "p25",
                    "median",
                    "p75",
                    "p90",
                    "state_fraction",
                    "state_transition_rate",
                    "longest_state_run_fraction",
                    "normalized_time_slope",
                ]
                * 2
                + ["face_detection_fraction"],
            },
        )
    train_indices, test_indices, test_subjects = grouped_subject_split(subjects, labels)
    evaluation_model = train_svm(features[train_indices], labels[train_indices])
    metrics = evaluate(
        evaluation_model, features[test_indices], labels[test_indices]
    )
    final_model = train_svm(features, labels)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    final_model.save(str(output_path))
    metadata = {
        "model": "OpenCV linear SVM over per-video temporal EAR/MAR summaries",
        "dataset": str(root),
        "source": "UTA-RLDD Videos Cropped By Faces; all duration folders",
        "label_source": "video parent directory; 0=non-drowsy, 10=drowsy",
        "frame_sampling_hz": sample_hz,
        "feature_names": [
            "mean",
            "std",
            "p10",
            "p25",
            "median",
            "p75",
            "p90",
            "state_fraction",
            "state_transition_rate",
            "longest_state_run_fraction",
            "normalized_time_slope",
        ]
        * 2
        + ["face_detection_fraction"],
        "video_counts": counts,
        "skipped_examples": skipped,
        "subjects": int(len(set(subjects.tolist()))),
        "test_subjects": test_subjects,
        "train_subjects": sorted(set(subjects.tolist()) - set(test_subjects)),
        "split": "subject-disjoint 75/25 split, seed 42",
        "test_metrics": metrics,
        "deployment_recommendation": (
            "not recommended: subject-disjoint accuracy is below 80%"
            if metrics["accuracy"] < 0.80
            else "research experiment only; requires live-video validation"
        ),
    }
    output_path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"[RESULT] UTA subject-disjoint validation accuracy: {metrics['accuracy']:.3f}")
    for label, result in metrics["classes"].items():
        print(
            f"[RESULT] UTA {label}: precision={result['precision']:.3f}, "
            f"recall={result['recall']:.3f}, F1={result['f1']:.3f}, "
            f"n={result['support']}"
        )
    if metrics["accuracy"] < 0.80:
        print(
            "[UYARI] UTA modeli canlı algılama için önerilmiyor "
            "(asgari hedef: birbirinden ayrı kişilerde %80 doğruluk)."
        )
    print(f"[INFO] Deney modeli kaydedildi: {output_path}")
    return metrics


def main():
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Train and validate eye and yawn models from the local labeled image dataset."
    )
    parser.add_argument("--train-dir", type=Path, default=project_root / "train")
    parser.add_argument("--model-dir", type=Path, default=project_root / "models")
    experiment_group = parser.add_mutually_exclusive_group()
    experiment_group.add_argument(
        "--mrl-eyes",
        action="store_true",
        help="Yalnızca MRL veri kümesiyle ayrı bir göz modeli eğitir ve değerlendirir.",
    )
    experiment_group.add_argument(
        "--uta-videos",
        action="store_true",
        help="Tüm UTA-RLDD süreleriyle ayrı bir video modeli eğitir ve değerlendirir.",
    )
    parser.add_argument(
        "--mrl-dir",
        type=Path,
        default=project_root / "mrlEyes_2018_01",
        help="Değiştirilmemiş MRL veri kümesinin yolu.",
    )
    parser.add_argument(
        "--uta-dir",
        type=Path,
        default=project_root / "UTA-RLDD Face Cropped Video",
        help="Değiştirilmemiş UTA-RLDD yüz kırpımlı video veri kümesinin yolu.",
    )
    parser.add_argument(
        "--uta-sample-hz",
        type=float,
        default=UTA_FRAME_SAMPLE_HZ,
        help="UTA videolarında saniyedeki yüz ölçümü sayısı (varsayılan: 1).",
    )
    parser.add_argument(
        "--alternative-method",
        action="store_true",
        help="HistGradientBoosting modelini gruplu çapraz doğrulama ile değerlendirir.",
    )
    args = parser.parse_args()

    if args.alternative_method and not (args.mrl_eyes or args.uta_videos):
        parser.error("--alternative-method için --mrl-eyes veya --uta-videos gerekir.")
    if args.uta_sample_hz <= 0:
        parser.error("--uta-sample-hz sıfırdan büyük olmalıdır.")
    if args.mrl_eyes:
        train_mrl_experiment(
            args.mrl_dir,
            args.model_dir / "experiments" / "mrl_eye_state_svm.yml",
            args.alternative_method,
        )
        return
    if args.uta_videos:
        model_stem = "uta_rldd_video_all_lengths_svm"
        if args.uta_sample_hz != UTA_FRAME_SAMPLE_HZ:
            model_stem = f"uta_rldd_video_all_lengths_{args.uta_sample_hz:g}fps_svm"
        train_uta_experiment(
            args.uta_dir,
            args.model_dir / "experiments" / f"{model_stem}.yml",
            args.alternative_method,
            args.uta_sample_hz,
        )
        return

    train_and_save(
        "eyes",
        args.train_dir,
        EYE_CLASSES,
        eye_features,
        args.model_dir / "eye_state_svm.yml",
    )
    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as face_mesh:
        train_and_save(
            "yawns",
            args.train_dir,
            MOUTH_CLASSES,
            mouth_features,
            args.model_dir / "mouth_state_svm.yml",
            face_mesh,
        )


if __name__ == "__main__":
    main()
