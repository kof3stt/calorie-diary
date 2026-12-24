# Распознавание продуктов без PyTorch

Папка работает самостоятельно на CPU. В `mobilenet_v3_large.onnx` уже находятся веса, список 123 классов с переводами, нормализация и softmax. В `predict.py` остались проверка целостности, чтение изображения, подготовка центрального квадрата и выбор трёх вариантов.

## Подготовка после клонирования

Если рядом с `predict.py` уже есть `mobilenet_v3_large.onnx` и `mobilenet_v3_large.sha256`, переходите к запуску. Чтобы создать их из весов в Git, выполните команды из корня проекта в настроенном окружении PyTorch.

```sh
uv run --no-sync --with onnx==1.24.0 --with onnxscript==0.7.2 python -X utf8 scripts/export_mobilenet_onnx.py --out examples/onnx
cd examples/onnx
```

Для передачи без PyTorch достаточно этой папки с графом, файлом контрольной суммы, скриптом, списком зависимостей и инструкцией.

## Одна фотография

Откройте терминал в папке с `predict.py`. Замените `photo.jpg` на путь к своему снимку. Для пути с пробелами используйте кавычки.

```sh
uv run --no-project --python 3.13 --with-requirements requirements.txt python predict.py photo.jpg
```

Без uv создайте отдельное окружение с Python 3.13. В Windows PowerShell это можно сделать так

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe predict.py photo.jpg
```

Для macOS и Linux

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python predict.py photo.jpg
```

Сеть нужна для первоначальной установки библиотек. Обработка фото происходит локально. Скрипт проверен в Windows с Python 3.13, ONNX Runtime 1.32.0, Pillow 13.0.0 и NumPy 2.5.4.

## Несколько снимков

```python
from pathlib import Path
from predict import Predictor

model = Predictor()
for path in Path("photos").glob("*.jpg"):
    candidates = model.predict(path.read_bytes())
    print(path.name, candidates)
```

Для каждого фото возвращаются три словаря с `name`, `name_ru` и `score`. Оценки рассчитаны по всем классам, их сумма в тройке может быть меньше единицы. Входные ограничения — JPEG, PNG или WebP, один кадр, не более 10 МиБ, 20 млн пикселей и отношение сторон до 32 к 1.

## Вызов графа из другого приложения

- Вход `rgb` имеет тип `uint8` и размеры `[224, 224, 3]`. Учтите EXIF, совместите прозрачность с белым фоном, приведите к RGB. Масштабируйте короткую сторону до 256 с билинейной интерполяцией. Обрежьте по центру до 224 × 224. Точные правила округления реализованы в `crop()`.
- Выход `probabilities` содержит 123 значения float32 после softmax. Для получения имён читайте JSON в `custom_metadata_map["classes"]`. При равенстве оценок сохраняйте порядок меток.
- В `source_sha256` хранится контрольная сумма исходного файла PyTorch. При обновлении модели заменяйте `.onnx` и `.sha256` вместе.

Для FastAPI проекта используйте основной комплект с `artifacts/mobilenet_v3_large.pt`. Этот пример предназначен для автономного распознавания. Модель не оценивает массу порции и калорийность по фотографии.
