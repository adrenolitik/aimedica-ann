"""
Aimedica ANN — проектирование и обучение нейронных сетей.

Пакет повторяет функциональность Neural Designer (Artelys) на современном
стеке Python: PyTorch, pandas, scikit-learn, PySide6/PyQt6.

Модули:
  core — ядро: архитектура, обучение, предсказание
  data — чтение данных, предобработка, проекты .ndproj
  gui  — графический редактор и просмотрщик
  cli  — командная строка
"""

__version__ = "1.0.0"
__all__ = [
    "NeuralEngine", "NetworkArchitecture", "LayerConfig",
    "ScalingParams", "BoundingParams",
    "ActivationFunction", "LossFunction", "TrainingAlgorithm",
    "create_mlp_architecture",
    "DataReader", "DataPreprocessor", "DatasetInfo", "ColumnInfo",
    "DataFormat", "StandardScaler", "MinMaxScaler", "LabelEncoder",
    "MissingValueHandler", "split_data",
    "ProjectManager", "Project", "ProjectMetadata", "DataReference",
]


def __getattr__(name):
    """Ленивая загрузка экспортов, чтобы CLI не тянул тяжёлые зависимости."""
    if name == "create_mlp_architecture":
        from .core.engine import create_mlp_architecture
        return create_mlp_architecture
    core_names = {
        "NeuralEngine", "NetworkArchitecture", "LayerConfig",
        "ScalingParams", "BoundingParams",
        "ActivationFunction", "LossFunction", "TrainingAlgorithm",
    }
    if name in core_names:
        from .core import engine
        return getattr(engine, name)
    data_names = {
        "DataReader", "DataPreprocessor", "DatasetInfo", "ColumnInfo",
        "DataFormat", "StandardScaler", "MinMaxScaler", "LabelEncoder",
        "MissingValueHandler", "split_data",
    }
    if name in data_names:
        from .data import reader
        return getattr(reader, name)
    project_names = {"ProjectManager", "Project", "ProjectMetadata", "DataReference"}
    if name in project_names:
        from .data import project
        return getattr(project, name)
    raise AttributeError(name)
