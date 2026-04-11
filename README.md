# Student Dropout Prediction — MLOps Pipeline

ML-система потоковой обработки данных для прогнозирования отчисления студентов. Реализована как FastAPI-сервис с батчевым обучением, инференсом и мониторингом data drift через Evidently.

## Документация

Подробное описание задачи, данных, моделей и CI/CD pipeline: **[doc/task.md](doc/task.md)**

## Быстрый старт

### Локальный запуск

```bash
# 1. Установить зависимости
pip install -r model_service/requirements.txt
pip install requests

# 2. Запустить ML-сервис
cd model_service
python -m uvicorn app:app --host 0.0.0.0 --port 8000

# 3. В другом терминале — отправить данные на обучение и инференс
python data_sender/sender.py --batch-size 500 --train-batches 2
```

### CI/CD (GitHub Actions)

Проект содержит два workflow:

| Workflow | Файл | Триггер | Описание |
|---|---|---|---|
| ML Training Pipeline | `.github/workflows/train.yml` | push / PR в main | Базовое обучение и инференс, сохранение логов и моделей |
| CRON Incremental Training | `.github/workflows/cron_training.yml` | push / PR / ежедневно в 10:00 UTC | Инкрементальное дообучение с загрузкой моделей из предыдущего запуска |

Артефакты каждого запуска (логи, модели, данные) доступны на вкладке **Actions** в GitHub-репозитории.

## Структура проекта

```
.
├── .github/workflows/
│   ├── train.yml               # Базовый CI/CD pipeline
│   └── cron_training.yml       # Инкрементальное обучение по расписанию
├── model_service/
│   ├── app.py                  # FastAPI-сервис (обучение, инференс, мониторинг)
│   └── requirements.txt
├── data_sender/
│   └── sender.py               # Отправка батчей данных в сервис
├── dataset/
│   └── student_dropout_dataset_v3.csv
├── models/                     # Сериализованные модели (генерируются при обучении)
├── storage/                    # Сырые батчи и предсказания (генерируются при работе)
├── doc/
│   └── task.md                 # Описание задачи и проектирование модели
└── requirements.txt
```
