"""Generate Russian A/B research report from the replay's measured aggregates."""
import argparse
import json
from pathlib import Path

import pandas as pd
from src.common import OUTPUT

LABELS = {
    "n": "Размеченные наблюдения", "requests": "Назначено запросов", "errors": "Ошибки классификации",
    "http_errors": "Ошибки HTTP (число)", "missing_labels": "Пропущенные метки", "accuracy": "Accuracy",
    "precision": "Precision (дефолт)", "recall": "Recall (дефолт)", "f1": "F1 (дефолт)",
    "roc_auc": "ROC-AUC", "fpr": "FPR: ложные признаки риска", "fnr": "FNR: пропущенный риск",
    "mean_latency_ms": "Средняя задержка сервера, мс", "p95_latency_ms": "P95 задержки сервера, мс",
    "http_error_rate": "Доля ошибок HTTP", "approval_rate": "Доля условных одобрений",
    "approved_default_rate": "Доля дефолтов среди условно одобренных",
    "reliable_approval_rate": "Доля одобренных надёжных", "reliable_rejected_rate": "Доля отклонённых надёжных",
    "risk_approved_rate": "Доля одобренных рискованных", "revenue_proxy": "Результат, усл. ед. на заявку",
    "ecl_proxy": "Убыток, усл. ед. на заявку",
}


def fmt(v, digits=4):
    if v is None or pd.isna(v):
        return "—"
    if int(v) == v:
        return f"{int(v):,}".replace(",", " ")
    return f"{v:.{digits}f}".replace(".", ",")


def p_fmt(v):
    if v is None:
        return "—"
    return f"{v:.6g}".replace(".", ",")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--metrics", type=Path, default=Path(OUTPUT))
    cli.add_argument("--report", type=Path, default=Path("AB_REPORT.md"))
    args = cli.parse_args(argv)
    read = lambda name: json.loads((args.metrics / name).read_text())
    ab, de, audit = [read(f) for f in ("ab_report.json","decision.json","routing_audit.json")]
    cmp = pd.read_csv(args.metrics/"ab_comparison.csv")
    v = ab["versions"]
    a,b = [ab["groups"][g] for g in "AB"]
    title = f"# A/B-эксперимент кредитной модели: {de['decision']}"
    rationale = de["reason"]
    if de["decision"] == "KEEP" and not de["guardrails"]["no_fnr_regression"]:
        delta_fnr = (b["fnr"]-a["fnr"])*100
        rationale = (f"Оставляем A: B пропускает на {fmt(delta_fnr,2)} п. п. больше дефолтов, "
                     "что превышает заранее установленную границу в 5 п. п.")
    lines = [
        title, "", rationale, "",
        f"Сравнивались зарегистрированные версии A (champion) **{v['A']}** и B (challenger) **{v['B']}**. "
        f"В исследовании `{ab['study']}` выполнено **{fmt(ab['n_unique'])}** независимых HTTP-запросов по "
        f"отложенным наблюдениям UCI, без повторного использования одной строки. План: {100-ab['b_pct']}/{ab['b_pct']}. "
        f"Фактические размеры: A = **{fmt(a['requests'])}**, B = **{fmt(b['requests'])}**.", "",
        "Это офлайн-симуляция через запущенные Flask и MLflow, а не работа с реальными клиентами. "
        "Модели видели только признаки, исход передавался через `POST /feedback` отдельно после ответа. "
        "Порог класса 1 (дефолт) — 0,5. Правила анализа заданы [протоколом](docs/methodology.md) до просмотра результатов.", "",
        "## Сравнение", "",
        "| Показатель | A | B | Δ B−A | Относительное Δ | Интерпретация |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in cmp.itertuples(index=False):
        rel = fmt(row.relative_delta*100,2)+"%" if not pd.isna(row.relative_delta) else "—"
        lines.append(f"| {LABELS.get(row.metric,row.metric)} | {fmt(row.A)} | {fmt(row.B)} | {fmt(row.delta)} | {rel} | {row.conclusion} |")
    lines += ["", f"**Почему Accuracy недостаточно.** Доля дефолтов ниже доли надёжных заёмщиков. "
              f"Из-за этого выигрыш по большинству может увеличить Accuracy, хотя пропускаются дефолты. "
              f"Здесь основная метрика F1 A = {fmt(a['f1'])}, B = {fmt(b['f1'])}; "
              f"Recall A = {fmt(a['recall']*100,2)}%, B = {fmt(b['recall']*100,2)}%.", "",
              f"Матрицы ошибок в порядке строк (факт 0/1) и столбцов (прогноз 0/1): "
              f"A = `{a['confusion_matrix']}`; B = `{b['confusion_matrix']}`.", "",
              "Графики: [метрики](reports/figures/ab_quality.png) · [ROC](reports/figures/ab_roc.png) · "
              "[матрицы ошибок](reports/figures/ab_confusion.png) · [трафик](reports/figures/ab_traffic.png) · "
              "[задержка](reports/figures/ab_latency.png).", "", "## Статистическая проверка", "",
              "Во всех тестах α = 0,05, интервалы двусторонние 95%. Интервал F1 применяется к основной гипотезе. "
              "Вспомогательные тесты не заменяют этот критерий. Для SRM эффект — доля B минус плановая доля.", "",
              "| Показатель | H₀ | H₁ | Метод | n A / B | Статистика | p | Эффект [95% ДИ] | Вывод |",
              "|---|---|---|---|---:|---:|---:|---:|---|"]
    for row in ab["statistical_tests"]:
        ci = "" if row["ci95_low"] is None else f" [{fmt(row['ci95_low'])}; {fmt(row['ci95_high'])}]"
        lines.append(f"| {row['name']} | {row['h0']} | {row['h1']} | {row['method']} | {fmt(row['n_A'])} / {fmt(row['n_B'])} | "
                     f"{fmt(row['statistic'])} | {p_fmt(row['p_value'])} | {fmt(row['effect'])}{ci} | {row['decision']} |")
    for row in ab["statistical_tests"]:
        if row.get("caveat"):
            lines.append(f"\n- **{row['name']}:** {row['caveat']}")
    lines += ["", "## Бизнес-интерпретация", "",
              "Считаем прогноз 0 условным одобрением. Корректное одобрение даёт +100 усл. ед.; пропущенный "
              "дефолт даёт −500; отказ 0. Поэтому итог на заявку — (100×TN − 500×FN)/n, а ожидаемый "
              "убыток-прокси — 500×FN/n. Ложное отклонение учтено как недополученная возможность получить +100. "
              "Доля одобрений описывает один этап воронки, но не измеряет конверсию. Пользовательская активность не измерялась: в UCI нет событий взаимодействия. "
              "Ни суммы, ни одобрения не являются фактом банковской деятельности.", "",
              f"В данном прогоне средний результат A составил **{fmt(a['revenue_proxy'],2)}**, B — "
              f"**{fmt(b['revenue_proxy'],2)}** усл. ед. на заявку; пропуск риска A — {fmt(a['fnr']*100,2)}%, "
              f"B — {fmt(b['fnr']*100,2)}%. Решение: **{de['decision']}**.", "",
              "## Техническая приёмка", "", "| План A/B | A | B | p SRM | Назначение стабильно |","|---|---:|---:|---:|---|"]
    for row in audit:
        lines.append(f"| {100-row['b_pct']}/{row['b_pct']} | {row['counts']['A']} | {row['counts']['B']} | {p_fmt(row['sample_ratio_p'])} | {'Да' if row['sticky'] else 'Нет'} |")
    lines += ["", "Проверки 50/50, 70/30 и 90/10 используют только синтетические записи без меток "
              "и не входят в оценку качества. Серверное время не включает сеть, запись события в SQLite и обратную связь.", "",
              "## Защитные условия", ""]
    guards = {
        "minimum_sample": "Не менее 2 500 размеченных наблюдений в каждой группе",
        "class_present": "Оба фактических класса присутствуют в обеих группах",
        "srm_pass": "SRM не выявил систематического перекоса распределения",
        "labels_complete": "Метки получены для всех успешных ответов",
        "no_fnr_regression": "Доля пропущенных дефолтов не выросла больше чем на 5 п. п.",
        "api_stable": "Доля ошибок HTTP в каждой группе не выше 1%",
        "latency_ok": "P95 B не выше 250 мс и не хуже A более чем на 100 мс",
        "positive_business": "Учебный бизнес-эффект B относительно A положителен",
        "version_integrity": "Версии зафиксированы и различаются",
    }
    for k,value in de["guardrails"].items():
        lines.append(f"- {'Пройдено' if value else 'Не пройдено'}: {guards.get(k,k)}.")
    lines += ["", "## Воспроизводимость", "",
              "После подготовки данных, прохождения ветви дрифта, регистрации моделей и запуска Flask: "
              "`python -m scripts.run_ab`. Повтор на тех же данных ведётся с отдельной базой SQLite при том же "
              "идентификаторе исследования; повторные запросы не добавляются к уже проведённому тесту. "
              "Не меняйте модель, порог или целевой критерий по этому набору. Для проверки последующей гипотезы "
              "нужны новые независимые наблюдения.", "",
              "[JSON с измерениями](reports/metrics/ab_report.json) · [Сравнение CSV](reports/metrics/ab_comparison.csv) · "
              "[Статистика CSV](reports/metrics/ab_tests.csv) · [Решение JSON](reports/metrics/decision.json).", ""]
    args.report.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
