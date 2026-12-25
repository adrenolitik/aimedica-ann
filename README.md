# Aimedica ANN

**Проектирование, обучение и применение нейронных сетей** — открытая
реализация идей Neural Designer (Artelys) на современном стеке Python:
PyTorch, NumPy, pandas, scikit-learn и Qt (PySide6 / PyQt6).

## Возможности

### Ядро обучения (`aimedica_ann/core/engine.py`)
- Архитектура, совместимая по смыслу с OpenNN:
  `ScalingLayer → PerceptronLayer(…)* → [BoundingLayer] → выход`
- **Функции активации**: linear, logistic (сигмоида), tanh, relu, leaky_relu,
  elu, selu, softplus, swish, gaussian, sin, cos
- **Функции потерь**: MSE, MAE, cross_entropy, BCE, Huber, SmoothL1, Poisson, cosine
- **Алгоритмы обучения**: градиентный спуск, сопряжённые градиенты,
  квазиньютон (L-BFGS), Левенберг–Марквардт, SGD, Adam, AdamW, RMSprop
- Автоматическое масштабирование входов (среднее/отклонение или мин/макс)
- Ранняя остановка, планировщик скорости обучения
- Устройство вычислений: CPU / CUDA / MPS (автовыбор)
- Сохранение и загрузка модели в формате `.ndproj` (ZIP: JSON + веса)

### Работа с данными (`aimedica_ann/data/`)
- Универсальный читатель: CSV, TSV, Excel, JSON, Parquet, HDF5, ARFF, NPZ,
  оригинальный `.ndp` и собственный `.ndproj`
- Автоопределение ролей столбцов (вход / цель / вес)
- Предобработка: StandardScaler, MinMaxScaler, LabelEncoder, MissingValueHandler
- Разбиение на обучающую / валидационную / тестовую выборки (со стратификацией)
- Проекты `.ndproj`: метаданные, архитектура, данные, веса, история

### Графический интерфейс (`aimedica_ann/gui/`)
- **Редактор**: визуальный конструктор сети, импорт данных и назначение ролей,
  настройка и запуск обучения, графики потерь и сводка модели, сохранение проектов
- **Просмотрщик**: загрузка модели, интерактивный ввод признаков, предсказание,
  анализ чувствительности входов (конечные разности)

### Командная строка (`aimedica_ann/cli/main.py`)
```bash
aimedica-ann train data.csv --targets target --epochs 100 --hidden 32 16
aimedica-ann predict model.ndproj new_data.csv -o predictions.csv
aimedica-ann info model.ndproj
aimedica-ann convert model.ndproj model.onnx
aimedica-ann gui
```

## Установка

```bash
git clone https://github.com/adrenolitik/aimedica-ann.git
cd aimedica-ann

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

Для графического интерфейса дополнительно установите PySide6:
```bash
pip install PySide6
```

## Быстрый старт

### Python API

```python
import numpy as np, torch
from torch.utils.data import TensorDataset, DataLoader
from aimedica_ann import (
    NeuralEngine, create_mlp_architecture, DataReader, split_data,
)

# 1. Данные
df, info = DataReader.read("data.csv")
splits = split_data(df, target_columns=["target"])

# 2. Архитектура
arch = create_mlp_architecture(
    input_size=len(info.input_columns),
    hidden_sizes=[32, 16],
    output_size=1,
)

# 3. Обучение
engine = NeuralEngine(arch, device="auto")
engine.configure_training(loss="mse", algorithm="adam", learning_rate=0.001)

def loader(part, shuffle):
    X, y = splits[part]
    return DataLoader(
        TensorDataset(torch.tensor(X, dtype=torch.float32),
                      torch.tensor(y, dtype=torch.float32)),
        batch_size=32, shuffle=shuffle,
    )

engine.fit(loader("train", True), loader("val", False),
           epochs=100, early_stopping=20)

# 4. Предсказание и сохранение
preds = engine.predict(splits["test"][0])
engine.save("model.ndproj")
```

### Командная строка

```bash
# Обучение на CSV
aimedica-ann train data.csv --targets target --epochs 200 --hidden 64 32 16

# Предсказание
aimedica-ann predict model.ndproj test_data.csv -o results.csv

# Сведения о модели
aimedica-ann info model.ndproj

# Экспорт в ONNX
aimedica-ann convert model.ndproj model.onnx

# Графический редактор
aimedica-ann gui
```

## Формат проекта `.ndproj`

```
model.ndproj (ZIP)
├── project.json          # метаданные, архитектура, конфиг, история
├── data.csv              # встроенный набор данных (необязательно)
├── weights.pt            # веса модели PyTorch
├── scaling.json          # параметры масштабирования
├── bounding.json         # параметры ограничения выхода
└── metadata.json         # версия формата и отметка времени
```

## Сборка исполняемого файла Windows

```bash
pip install pyinstaller
pyinstaller --name aimedica-ann --onedir --noconfirm entry.py \
  --hidden-import=torch --hidden-import=numpy --hidden-import=pandas \
  --hidden-import=sklearn --hidden-import=scipy \
  --hidden-import=aimedica_ann.core.engine \
  --hidden-import=aimedica_ann.data.reader \
  --hidden-import=aimedica_ann.data.project \
  --hidden-import=aimedica_ann.cli.main
```

Готовый каталог `dist/aimedica-ann/` содержит `aimedica-ann.exe` и папку
`_internal/` со всеми зависимостями — Python на машине пользователя не нужен.

## Сравнение с оригинальным Neural Designer

| Компонент | Neural Designer | Aimedica ANN |
|-----------|-----------------|--------------|
| Язык | C++ | Python |
| ML-бэкенд | OpenNN (собственная библиотека) | PyTorch |
| Параллелизм | OpenMP | PyTorch (CUDA / MPS / CPU) |
| Графический интерфейс | Qt 5 (C++) | PySide6 / PyQt6 (Python) |
| Формат проекта | `.ndp` (ZIP + XML) | `.ndproj` (ZIP + JSON) |
| Лицензия | Коммерческая | MIT |
| Платформы | Windows | Windows / Linux / macOS |

## Происхождение проекта

Проект создан по результатам реверс-инжиниринга оригинального установщика
Neural Designer 4.2.0 (`neural_designer_setup_4_2_0_x64.exe`): анализа
PE-разделов, импортов Qt5/OpenMP/CUDA, строк и символов OpenNN. Полученные
сведения переосмыслены и реализованы заново на Python — исходный код
оригинала не копировался.

Neural Designer — товарный знак Artelys. Настоящий проект с Artelys
не связан и ею не одобрен.

## Лицензия

MIT — см. файл [LICENSE](LICENSE).
