# Smart Trash AI

Pet project по компьютерному зрению для распознавания бытовых отходов в реальном времени. Проект использует дообученную модель `YOLOv8 Nano` и пайплайн на `OpenCV` для детекции мусора с веб-камеры или видеофайла и показывает, как ИИ можно применить к автоматической сортировке отходов.

## Что делает проект

- распознает бытовые отходы с камеры или из видео
- выполняет детекцию объектов в реальном времени с помощью `YOLOv8`
- отображает результаты прямо на видеопотоке
- представляет AI-модуль проекта «Умная мусорка» в виде локального демо-приложения

## Стек

- Python
- YOLOv8 Nano
- Ultralytics
- OpenCV
- Kaggle
- PyYAML

## Структура проекта

```text
.
├── assets/
│   └── images/
│       └── IMG_3833.MOV
├── models/
│   └── best.pt
├── src/
│   ├── app.py
│   └── train_model.py
└── README.md
```

## Модель и классы

Модель обучалась на шести категориях отходов:

- `Cardboard` — картон
- `Glass` — стекло
- `Metal` — металл
- `Paper` — бумага
- `Plastic` — пластик
- `Trash` — прочий мусор

Обученные веса находятся в `models/best.pt`.

## Обучение модели

Для обучения используется файл [src/train_model.py](src/train_model.py), подготовленный на основе Kaggle Notebook.

Параметры обучения:

- среда обучения: `Kaggle`
- базовая модель: `yolov8n.pt`
- эпохи: `10`
- размер изображения: `640`
- batch size: `16`

Что делает training-скрипт:

- ищет датасет в `/kaggle/input`
- определяет пути `train/valid` или `train/test`
- формирует конфиг `my_data.yaml` в `/kaggle/working`
- запускает обучение `YOLOv8 Nano` с параметрами проекта: `epochs=10`, `imgsz=640`, `batch=16`
- сохраняет артефакты обучения в `/kaggle/working/smart_trash_project/train_run`
- копирует лучший вес в `models/best.pt`

Важно:

- из training-файла убрана notebook-команда `!pip install ultralytics`, потому что она не работает в обычном `.py`
- файл приведён к виду, который можно хранить в репозитории и запускать в Kaggle как обычный Python-скрипт
- после завершения обучения лучший вес автоматически сохраняется в `models/best.pt`


## Видео в проекте

Сейчас в проект загружен файл:

- `assets/images/IMG_3833.MOV` — тестовое видео

## Как запустить

### 1. Создать и активировать виртуальное окружение

```bash
python -m venv .venv
source .venv/bin/activate
```

Для Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 2. Установить зависимости

```bash
pip install -r requirements.txt
```

### 3. Запустить демо

Запуск с веб-камеры:

```bash
python src/app.py
```

Запуск с видеофайла:

```bash
python src/app.py --source assets/images/IMG_3833.MOV
```

Дополнительные параметры:

```bash
python src/app.py --confidence 0.5 --source 0
```

Запуск обучения в Kaggle:

```bash
python src/train_model.py
```

После обучения лучший файл весов будет скопирован в:

```text
models/best.pt
```
