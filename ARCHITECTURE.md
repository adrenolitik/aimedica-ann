# Архитектура Aimedica ANN

```
aimedica_ann/
├── __init__.py             ленивые экспорты публичного API
├── core/
│   ├── __init__.py
│   └── engine.py           NeuralEngine, архитектура, слои, обучение, .ndproj
├── data/
│   ├── __init__.py
│   ├── reader.py           DataReader, предобработка, разбиение выборок
│   └── project.py          ProjectManager — проекты .ndproj
├── cli/
│   ├── __init__.py
│   └── main.py             train / predict / info / convert / gui
└── gui/
    ├── __init__.py
    ├── main_window.py      редактор (PySide6 / PyQt6)
    └── viewer.py           просмотрщик и анализ чувствительности
```

## Поток данных

```
файл данных ──► DataReader ──► DataFrame + DatasetInfo
                                     │
                                 split_data
                                     │
                               TensorDataset / DataLoader
                                     │
  NetworkArchitecture ──► NeuralNetwork (PyTorch) ──► обучение / предсказание
                                     │
                            .ndproj (ZIP: JSON + веса)
```

## Слои сети

| Слой | Назначение | Аналог в OpenNN |
|------|------------|-----------------|
| `ScalingLayer` | Нормализация входов (mean/std или min/max) | ScalingLayer |
| `PerceptronLayer` | Linear + активация (+ BatchNorm, Dropout) | PerceptronLayer |
| `BoundingLayer` | Ограничение выхода диапазоном | BoundingLayer |
| `ProbabilisticLayer` | Выход для классификации (softmax) | ProbabilisticLayer |

## Ключевые классы

- `NeuralEngine` — построение модели, настройка обучения (`configure_training`),
  подготовка данных (`prepare_data`), обучение (`fit`), предсказание (`predict`),
  сохранение/загрузка (`save` / `load`).
- `NetworkArchitecture` + `LayerConfig` — декларативное описание сети,
  сериализуемое в JSON.
- `DataReader` — автоопределение формата по расширению, анализ столбцов.
- `ProjectManager` — CRUD для файлов `.ndproj`.

## Поддерживаемые форматы

| Вход | Примечание |
|------|------------|
| `.csv`, `.tsv`, `.txt` | pandas |
| `.xlsx`, `.xls` | pandas + openpyxl |
| `.json` | pandas |
| `.parquet` | pyarrow |
| `.h5`, `.hdf5` | pytables / pandas |
| `.arff` | scipy |
| `.npz` | numpy |
| `.ndp` | ZIP: CSV / XML внутри |
| `.ndproj` | собственный формат |
