# Аудит по оригинальному заданию «ML-процесс от мониторинга до A/B теста»

[Условие преподавателя](https://drive.google.com/file/d/1FeaZ3Hs9rH4aBtK1ZDlLm3TQkTO44aBh/view), повторная сверка после прогона. Статус ✅ означает подтверждение фактическим результатом, не только написанный код. Эксперимент учебный; ярлык Production обозначает активную модель в локальной системе.

| Требование | Реализация | Файл или ссылка | Подтверждение | Статус | Замечания |
|---|---|---|---|---|---|
| 1. Airflow следит за дрифтом и запускает обучение только при превышении порога | Валидация, PSI, `@daily`, ручной запуск и условная ветка | [DAG](../dags/credit_retraining.py) | [Обе ветки исполнены](../reports/metrics/airflow_execution.json), строгое равенство 0,2 проверено тестом | ✅ | Ежедневный вход задаётся внешним пакетом |
| 2. AutoML: setup → compare_models → save_model | PyCaret 3.3.2, 3 фолда, отбор по F1 | [Обучение](../src/training.py) | [9 строк фактического сравнения](../reports/metrics/automl_leaderboard.csv) | ✅ | Независимый A/B не прочитан обучением |
| 3. Параметры и результаты в MLflow | `log_experiment=True` и явные артефакты | [Эксперименты](EXPERIMENTS.md) | [Setup и девять запусков с параметрами](../reports/metrics/automl_runs.json) | ✅ | Для параметров CatBoost сохранён источник metadata fallback |
| 4. Registry, прозрачные стадии, версии и смена роли | `champion` / `challenger` / `rollback` и tags | [Registry](../src/registry.py) | [v1](../reports/metrics/baseline.json), [v2](../reports/metrics/candidate.json), controlled promote/rollback | ✅ | В эксперименте v2 не продвигалась |
| 5. Flask делит трафик | Стабильное назначение, доли меняются без рестарта | [API](API.md) | [Проверены 50/50, 70/30, 90/10](../reports/metrics/routing_audit.json) | ✅ | Основной эксперимент 50/50 |
| 6. Все заявки логируются с версией | Локальный SQLite, метки через защищённый feedback | [Flask](../api/app.py) | Через HTTP подтверждены и связаны 6 800 записей | ✅ | Идентификаторы и сырые признаки не публикуются |
| 7. ML-метрики в едином отчёте | AUC, confusion matrices, F1, Accuracy, Precision, Recall, FPR/FNR, задержки | [Отчёт](../AB_REPORT.md) | [JSON](../reports/metrics/ab_report.json), [CSV](../reports/metrics/ab_comparison.csv) | ✅ | Отделены ошибки классификации и HTTP |
| 8. Бизнес-контроль | Одобрение, дефолт среди одобренных, условный финансовый результат и ECL-прокси | [Протокол](methodology.md) | Риск и деньги посчитаны на результатах A/B | ✅ | Не коммерческая выручка |
| 9. Статистический анализ | Welch t-test, χ², SRM, bootstrap F1, интервалы | [Статистика](../reports/metrics/ab_tests.csv) | ΔF1 −0,0657; 95% ДИ [−0,1105; −0,0228] | ✅ | Одна заранее заданная основная метрика |
| 10. Управление конфигурацией | JSON-пороги, отдельные зависимости, секреты из окружения | [env](../.env.example), [Compose](../compose.yaml) | Локальный запуск с окружением и HTTP-серверами, GitHub проверки отдельно | ✅ | Сырые секреты не в Git |
| 11. Версионирование кода и проверка | Git, CI и запуск тестов | [GitHub Actions](https://github.com/SamDerden/ML-Retraining-AB-Testing/actions) | 15 локальных тестов; [сквозной CI — Success](https://github.com/SamDerden/ML-Retraining-AB-Testing/actions/runs/50835296341) | ✅ | Успешный прогон опубликован; есть скриншот |
| 12. Демонстрация работающего пайплайна | PPTX/PDF и реальные скриншоты приложений | [Скриншоты](../reports/screenshots/) | Airflow, MLflow, Flask, отчёт A/B | ✅ | Презентация передаётся учебному пользователю отдельно |
| 13. A/B результаты и решение | Три исхода PROMOTE / KEEP / INCONCLUSIVE | [Решение KEEP](../reports/metrics/decision.json) | Выбрано по измеренному снижению F1 и нарушению FNR | ✅ | CatBoost v1 оставлена активной |
| 14. Отдельный публичный репозиторий | Исходники и измеренные агрегаты | [GitHub](https://github.com/SamDerden/ML-Retraining-AB-Testing) | Публичный main | ✅ | ML-Monitoring не менялся |
| Реальное поведение клиентов | Conversion и Engagement не наблюдаются | [Допущения](methodology.md) | Approval Rate показан только как шаг учебной воронки | ⚪ | Нужен полевой эксперимент |
