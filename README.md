# Небольшой ML-Pipeline

## Установка зависимостей

Любой пользователь может развернуть проект так:
```
git clone <repo>
pip install -r requirements.txt 
dvc pull
dvc repro
mlflow ui
```
## Структура проекта

```
data/
  raw/         # исходные данные (DVC)
  prod/        # подготовленные данные (generate)
src/
  prepare.py   # подготовка данных
  train.py     # обучение модели
  model/       # модель (артефакт)
params.yaml    # параметры модели
dvc.yaml       # описание пайплайна
requirements.txt
```

