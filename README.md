# Небольшой ML-Pipeline

## Установка зависимостей

Любой пользователь может развернуть проект так:
```
git clone https://github.com/alexkondrashov7/mlops_hw1_Kondrashov_AV.git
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

