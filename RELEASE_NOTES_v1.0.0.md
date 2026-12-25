# Aimedica ANN 1.0.0 (Windows x64)

Открытая реализация идей Neural Designer на Python/PyTorch.
Первый выпуск: ядро обучения, работа с данными, CLI и графический редактор.

## Что в архиве

```
aimedica-ann/
├── aimedica-ann.exe      — исполняемый файл (CLI)
├── _internal/            — все зависимости (Python 3.11, PyTorch, pandas, …)
├── README.md             — описание проекта
└── LICENSE               — лицензия MIT
```

Установка не требуется: распакуйте архив и запускайте `aimedica-ann.exe`.
Python и библиотеки уже внутри.

## Быстрый старт

```cmd
REM справка
aimedica-ann.exe --help

REM обучение на CSV (столбец-цель называется target)
aimedica-ann.exe train data.csv --targets target --epochs 100 --hidden 32 16

REM предсказание
aimedica-ann.exe predict model.ndproj new_data.csv -o predictions.csv

REM сведения о модели
aimedica-ann.exe info model.ndproj

REM экспорт в ONNX (нужен пакет onnx; в сборку не включён)
aimedica-ann.exe convert model.ndproj model.onnx
```

## Возможности CLI

| Команда | Назначение |
|---------|------------|
| `train` | Обучение: `--hidden`, `--activation`, `--dropout`, `--loss`, `--algorithm`, `--lr`, `--epochs`, `--batch`, `--early-stop`, `--probabilistic` |
| `predict` | Предсказание по модели `.ndproj` |
| `info` | Архитектура, параметры, история обучения |
| `convert` | Экспорт весов в `.pt` / `.onnx` |
| `gui` | Графический редактор (требует `pip install PySide6` — в сборку не входит) |

## Примечания

- Графический интерфейс в сборку не включён (без PySide6). Для GUI установите
  PySide6 и запустите из исходников: `pip install .[gui]` и `aimedica-ann gui`.
- Экспорт ONNX требует пакет `onnx` (не входит в сборку).
- Вычисления идут на CPU (сборка без CUDA).
- Формат проекта — `.ndproj` (ZIP: JSON + `data.csv` + веса PyTorch).

## Контрольная сумма SHA-256

```
860191c8f95049c882596818b71d67c6634ecd2426a4cfa9b50c284fa66a1175  aimedica-ann-1.0.0-win64.zip
```
