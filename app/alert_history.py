import csv
import re
import tempfile
from datetime import datetime
from pathlib import Path


class AlertHistory:
    ALERT_LABELS = {
        "sleepy": "Uyku",
        "yawning": "Esneme",
        "distracted": "Dikkat dağınıklığı",
    }
    CSV_FIELDS = (
        "Oturum Başlangıcı",
        "Uyarı Zamanı",
        "Oturumda Geçen Süre (sn)",
        "Uyarı Türü",
        "Tetikleme Nedeni",
        "Ölçüm",
    )

    def __init__(self, project_root):
        self.csv_path = Path(project_root) / "logs" / "uyari_gecmisi.csv"
        self.session_started_at = datetime.now().astimezone()
        self.session_id = self._format_timestamp(self.session_started_at.isoformat())
        self.events = []
        self._active = {key: False for key in self.ALERT_LABELS}
        self._upgrade_csv()
        self._ensure_session_separators()

    def _upgrade_csv(self):
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            return

        with self.csv_path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            current_schema = tuple(reader.fieldnames or ()) == self.CSV_FIELDS
            old_rows = list(reader)
            if current_schema and all(
                self._is_normalized_row(row)
                for row in old_rows
            ):
                return

        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8-sig",
                newline="",
                dir=self.csv_path.parent,
                prefix=f".{self.csv_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as file:
                temporary_path = Path(file.name)
                writer = csv.DictWriter(file, fieldnames=self.CSV_FIELDS)
                writer.writeheader()
                for row in old_rows:
                    old_label = row.get("Uyarı Türü", row.get("Uyarı", ""))
                    label = old_label
                    if "Tetikleme Nedeni" in row:
                        details = row.get("Tetikleme Nedeni") or ""
                        measurement = row.get("Ölçüm") or ""
                        if measurement:
                            if re.fullmatch(
                                r"[+-]?\d+(?:\.\d+)?°(?:;\s*[+-]?\d+(?:\.\d+)?°)*",
                                measurement,
                            ):
                                cause_matches = re.findall(
                                    r"baş eğimi|baş dönüşü",
                                    details,
                                    re.IGNORECASE,
                                )
                                if cause_matches:
                                    reason = "; ".join(
                                        dict.fromkeys(
                                            "BAŞ EĞİMİ"
                                            if cause.upper().startswith("BAŞ EĞ")
                                            else "BAŞ DÖNÜŞÜ"
                                            for cause in cause_matches
                                        )
                                    )
                                else:
                                    reason, measurement = self._split_details(
                                        f"{details} — {measurement}"
                                    )
                            else:
                                details = f"{details} — {measurement}"
                                reason, measurement = self._split_details(details)
                        else:
                            reason, measurement = self._split_details(details)
                    else:
                        label, separator, details = old_label.partition(" (neden: ")
                        if separator and details.endswith(")"):
                            details = details[:-1]
                        else:
                            label, details = old_label, ""
                        reason, measurement = self._split_details(details)
                    session_started_at = row.get(
                        "Oturum Başlangıcı", row.get("Oturum başlangıcı", "")
                    )
                    alert_time = row.get(
                        "Uyarı Zamanı", row.get("Uyarı zamanı", "")
                    )
                    writer.writerow(
                        {
                            "Oturum Başlangıcı": self._format_timestamp(
                                session_started_at
                            ),
                            "Uyarı Zamanı": self._format_timestamp(alert_time),
                            "Oturumda Geçen Süre (sn)": row.get(
                                "Oturumda Geçen Süre (sn)",
                                row.get("Oturum süresi (sn)", ""),
                            ),
                            "Uyarı Türü": label,
                            "Tetikleme Nedeni": reason,
                            "Ölçüm": measurement,
                        }
                    )
            temporary_path.replace(self.csv_path)
        except Exception:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            raise

    @classmethod
    def _is_normalized_row(cls, row):
        reason = row.get("Tetikleme Nedeni") or ""
        measurement = row.get("Ölçüm") or ""
        if not reason and not measurement:
            normalized_details = True
        elif measurement and re.fullmatch(
            r"[+-]?\d+(?:\.\d+)?°(?:;\s*[+-]?\d+(?:\.\d+)?°)*",
            measurement,
        ):
            normalized_details = all(
                cause in {"BAŞ EĞİMİ", "BAŞ DÖNÜŞÜ"}
                for cause in reason.split("; ")
            )
        else:
            details = f"{reason} — {measurement}" if measurement else reason
            normalized_reason, normalized_measurement = cls._split_details(details)
            normalized_details = (reason, measurement) == (
                normalized_reason,
                normalized_measurement,
            )
        return (
            normalized_details
            and all(
                not row.get(field)
                or cls._format_timestamp(row[field]) == row[field]
                for field in ("Oturum Başlangıcı", "Uyarı Zamanı")
            )
        )

    @staticmethod
    def _format_timestamp(value):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return value
        return parsed.strftime("%d.%m.%Y %H:%M:%S")

    @staticmethod
    def _split_details(details):
        causes = []
        measurements = []
        for detail in re.split(r",\s*|\s*\|\s*", details):
            cause_matches = re.findall(
                r"baş eğimi|baş dönüşü", detail, re.IGNORECASE
            )
            measurement_matches = re.findall(
                r"(pitch|yaw)\s*=?\s*([+-]?\d+(?:\.\d+)?)°",
                detail,
                re.IGNORECASE,
            )
            if cause_matches:
                causes.append(
                    "BAŞ EĞİMİ"
                    if cause_matches[0].upper().startswith("BAŞ EĞ")
                    else "BAŞ DÖNÜŞÜ"
                )
                for axis, value in measurement_matches:
                    measurements.append(f"{value}°")
            elif measurement_matches:
                for axis, value in measurement_matches:
                    causes.append(
                        "BAŞ EĞİMİ" if axis.lower() == "pitch" else "BAŞ DÖNÜŞÜ"
                    )
                    measurements.append(f"{value}°")
            elif detail:
                causes.append(detail.capitalize())
        return "; ".join(dict.fromkeys(causes)), "; ".join(measurements)

    def _ensure_session_separators(self):
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            return

        with self.csv_path.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.reader(file))
        if not rows:
            return

        formatted_rows = [rows[0]]
        previous_session = None
        for row in rows[1:]:
            if not row or not any(row):
                continue
            session_id = row[0]
            if previous_session is not None and session_id != previous_session:
                formatted_rows.append([])
            formatted_rows.append(row)
            previous_session = session_id

        if formatted_rows == rows:
            return

        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8-sig",
                newline="",
                dir=self.csv_path.parent,
                prefix=f".{self.csv_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as file:
                temporary_path = Path(file.name)
                csv.writer(file).writerows(formatted_rows)
            temporary_path.replace(self.csv_path)
        except Exception:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            raise

    def update(self, active_states, elapsed_seconds, event_details=None):
        event_details = event_details or {}
        new_events = []
        for key, label in self.ALERT_LABELS.items():
            active = bool(active_states.get(key, False))
            if active and not self._active[key]:
                event = {
                    "time": datetime.now().astimezone(),
                    "elapsed_seconds": max(0.0, float(elapsed_seconds)),
                    "label": label,
                    "details": str(event_details.get(key, "")).strip(),
                }
                self._append_csv(event)
                self.events.append(event)
                new_events.append(event)
            self._active[key] = active
        return new_events

    def _append_csv(self, event):
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        needs_header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
        previous_session = None
        if not needs_header:
            with self.csv_path.open(encoding="utf-8-sig", newline="") as file:
                for row in csv.DictReader(file):
                    session_id = row.get("Oturum Başlangıcı")
                    if session_id:
                        previous_session = session_id

        with self.csv_path.open("a", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=self.CSV_FIELDS)
            if needs_header:
                writer.writeheader()
            elif previous_session and previous_session != self.session_id:
                file.write("\r\n")
            reason, measurement = self._split_details(event["details"])
            writer.writerow(
                {
                    "Oturum Başlangıcı": self.session_id,
                    "Uyarı Zamanı": self._format_timestamp(
                        event["time"].isoformat(timespec="seconds")
                    ),
                    "Oturumda Geçen Süre (sn)": round(event["elapsed_seconds"], 1),
                    "Uyarı Türü": event["label"],
                    "Tetikleme Nedeni": reason,
                    "Ölçüm": measurement,
                }
            )
