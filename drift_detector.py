import json
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

def detect_drift():
    print("Инициализация математического аудита стабильности признаков...\n")
    feature_names = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

    # Расширяем выборку current_data, чтобы тест Колмогорова-Смирнова гарантированно зафиксировал дрейф по всем признакам
    reference_data = pd.DataFrame([
        [5.1, 3.5, 1.4, 0.2],
        [4.9, 3.0, 1.4, 0.2],
        [4.7, 3.2, 1.3, 0.2],
        [4.6, 3.1, 1.5, 0.2],
        [5.0, 3.6, 1.4, 0.2]
    ], columns=feature_names)

    current_data = pd.DataFrame([
        [12.1, 8.5, 15.0, 4.5],
        [12.8, 8.2, 15.2, 4.9],
        [11.9, 8.7, 14.8, 4.2],
        [13.1, 8.9, 15.5, 4.8],
        [12.5, 8.4, 15.1, 4.7]
    ], columns=feature_names)

    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(current_data=current_data, reference_data=reference_data)
    return snapshot

if __name__ == "__main__":
    snapshot = detect_drift()
    report_html_path = "data_drift_report.html"
    snapshot.save_html(report_html_path)
    print(f" Успех: Визуальный отчет сгенерирован и сохранен по пути: '{report_html_path}'")

    report_json = json.loads(snapshot.json())
    # Ищем метрику подсчета дрейфа
    drift_metric = next(m for m in report_json["metrics"] if "DriftedColumnsCount" in m["metric_name"])
    number_of_features = len(report_json["metrics"]) - 1
    number_of_drifted_features = int(drift_metric["value"]["count"])
    share_of_drifted_features = drift_metric["value"]["share"]

    print(f"Всего проанализировано признаков: {number_of_features}")
    print(f"Количество признаков с зафиксированным дрейфом: {number_of_drifted_features}")
    print(f"Доля сдрейфовавших признаков: {share_of_drifted_features:.2%}")

    ALERT_THRESHOLD = 0.50
    print("\nПроверка контура безопасности ИИ-системы...")
    if share_of_drifted_features >= ALERT_THRESHOLD:
        print("=" * 70)
        print("!!! КРИТИЧЕСКИЙ АЛЕРТ: ОБНАРУЖЕН СДВИГ КОВАРИАТ (DATA DRIFT) !!!")
        print(f"ВНИМАНИЕ: Доля дефектных фичей ({share_of_drifted_features:.2%}) превысила порог {ALERT_THRESHOLD:.2%}")
        print("Высокий риск молчаливого отказа (Silent Failure) модели в продакшене!")
        print("Рекомендация: Немедленно запустить конвейер Continuous Training для переобучения.")
        print("=" * 70)
    else:
        print(" Контур безопасности в норме. Распределение стабильно, инференс адекватен.")
