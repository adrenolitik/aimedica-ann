"""
Управление проектами Neural Designer (.ndproj).

Формат .ndproj — ZIP-архив:
  project.json          — метаданные, архитектура, конфиг обучения, история
  data.csv              — встроенный набор данных (если есть)
  weights.pt            — веса модели PyTorch
  scaling.json          — параметры масштабирования
  bounding.json         — параметры ограничения выхода
  metadata.json         — версия формата и отметка времени
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ProjectMetadata:
    """Метаданные проекта."""
    name: str
    version: str = "1.0"
    created: str = field(default_factory=lambda: datetime.now().isoformat())
    modified: str = field(default_factory=lambda: datetime.now().isoformat())
    author: str = ""
    description: str = ""
    tags: List[str] = field(default_factory=list)
    problem_type: str = "regression"   # regression | classification | forecasting | association
    framework: str = "aimedica-ann"

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "ProjectMetadata":
        return cls(**data)


@dataclass
class DataReference:
    """Ссылка на набор данных."""
    source_type: str = "internal"       # internal | file | database | url
    path: str = ""
    format: str = "csv"
    target_columns: List[str] = field(default_factory=list)
    input_columns: List[str] = field(default_factory=list)
    weight_column: Optional[str] = None
    preprocessing: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "DataReference":
        return cls(**data)


@dataclass
class Project:
    """Полное описание проекта."""
    metadata: ProjectMetadata
    architecture: Dict
    training_config: Dict
    data_reference: DataReference
    history: Dict = field(default_factory=dict)
    scaling_params: Optional[Dict] = None
    bounding_params: Optional[Dict] = None
    results: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "metadata": self.metadata.to_dict(),
            "architecture": self.architecture,
            "training_config": self.training_config,
            "data_reference": self.data_reference.to_dict(),
            "history": self.history,
            "scaling_params": self.scaling_params,
            "bounding_params": self.bounding_params,
            "results": self.results,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "Project":
        data = dict(data)
        data["metadata"] = ProjectMetadata.from_dict(data["metadata"])
        data["data_reference"] = DataReference.from_dict(data["data_reference"])
        return cls(**data)


class ProjectManager:
    """Сохранение и загрузка проектов .ndproj."""

    EXTENSION = ".ndproj"
    MANIFEST_FILE = "project.json"

    def __init__(self):
        self.project: Optional[Project] = None
        self.data: Optional[pd.DataFrame] = None
        self.project_path: Optional[Path] = None

    def create_new(self, name: str, architecture: Dict, training_config: Dict,
                   data: Optional[pd.DataFrame] = None,
                   target_columns: Optional[List[str]] = None,
                   **metadata_kwargs) -> Project:
        """Создать новый проект."""
        metadata = ProjectMetadata(name=name, **metadata_kwargs)
        targets = target_columns or []
        data_ref = DataReference(
            source_type="internal" if data is not None else "file",
            path="data.csv" if data is not None else "",
            target_columns=targets,
            input_columns=[c for c in data.columns if c not in targets]
            if data is not None else [],
        )
        project = Project(
            metadata=metadata,
            architecture=architecture,
            training_config=training_config,
            data_reference=data_ref,
        )
        if data is not None:
            self.data = data
        self.project = project
        return project

    def save(self, path: Union[str, Path], engine=None) -> Path:
        """Сохранить проект в файл .ndproj.

        Если передан ``engine`` (NeuralEngine), в архив добавляются веса,
        архитектура и параметры масштабирования — такой файл одновременно
        читается через ``NeuralEngine.load``.
        """
        if self.project is None:
            raise ValueError("Нет проекта для сохранения")

        path = Path(path)
        if path.suffix != self.EXTENSION:
            path = path.with_suffix(self.EXTENSION)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.project.metadata.modified = datetime.now().isoformat()

        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(
                self.MANIFEST_FILE,
                json.dumps(self.project.to_dict(), indent=2, ensure_ascii=False),
            )
            if (self.project.data_reference.source_type == "internal"
                    and self.data is not None):
                buf = io.StringIO()
                self.data.to_csv(buf, index=False)
                zf.writestr("data.csv", buf.getvalue())
            zf.writestr(
                "metadata.json",
                json.dumps({
                    "format_version": "1.0",
                    "saved_at": datetime.now().isoformat(),
                    "framework": self.project.metadata.framework,
                }, indent=2),
            )

            if engine is not None and engine.model is not None:
                import torch
                from ..core.engine import _to_serializable
                zf.writestr(
                    "architecture.json",
                    json.dumps(_to_serializable(engine.architecture.to_dict()),
                               indent=2, ensure_ascii=False),
                )
                buf = io.BytesIO()
                torch.save(engine.model.state_dict(), buf)
                zf.writestr("weights.pt", buf.getvalue())
                zf.writestr(
                    "training_config.json",
                    json.dumps(_to_serializable(engine.training_config),
                               indent=2, ensure_ascii=False),
                )
                zf.writestr(
                    "history.json",
                    json.dumps(_to_serializable(engine.history),
                               indent=2, ensure_ascii=False),
                )
                if engine.model.scaling_params:
                    zf.writestr(
                        "scaling.json",
                        json.dumps(_to_serializable(engine.model.scaling_params.to_dict()),
                                   indent=2, ensure_ascii=False),
                    )
                if engine.model.bounding_params:
                    zf.writestr(
                        "bounding.json",
                        json.dumps(_to_serializable(engine.model.bounding_params.to_dict()),
                                   indent=2, ensure_ascii=False),
                    )

        self.project_path = path
        logger.info("Проект сохранён: %s", path)
        return path

    def load(self, path: Union[str, Path]) -> Project:
        """Загрузить проект из файла .ndproj."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Файл проекта не найден: {path}")

        with zipfile.ZipFile(path, "r") as zf:
            if self.MANIFEST_FILE not in zf.namelist():
                # Совместимость: файл создан только NeuralEngine.save
                if "architecture.json" in zf.namelist():
                    arch = json.loads(zf.read("architecture.json"))
                    tc = {}
                    if "training_config.json" in zf.namelist():
                        tc = json.loads(zf.read("training_config.json"))
                    self.project = Project(
                        metadata=ProjectMetadata(name=path.stem),
                        architecture=arch,
                        training_config=tc,
                        data_reference=DataReference(source_type="internal",
                                                     path="data.csv"),
                    )
                else:
                    raise ValueError(
                        f"Некорректный файл проекта: отсутствует {self.MANIFEST_FILE}"
                    )
            else:
                self.project = Project.from_dict(
                    json.loads(zf.read(self.MANIFEST_FILE))
                )
            if ("data.csv" in zf.namelist()
                    and self.project.data_reference.source_type == "internal"):
                with zf.open("data.csv") as f:
                    self.data = pd.read_csv(f)

        self.project_path = path
        logger.info("Проект загружен: %s", path)
        return self.project

    def export_model(self, path: Union[str, Path], engine_state: Optional[Dict] = None):
        """Экспортировать обученную модель (веса + архитектура)."""
        if self.project is None:
            raise ValueError("Проект не загружен")

        path = Path(path)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(
                "architecture.json",
                json.dumps(self.project.architecture, indent=2, ensure_ascii=False),
            )
            if engine_state and "weights" in engine_state:
                import torch
                buf = io.BytesIO()
                torch.save(engine_state["weights"], buf)
                zf.writestr("weights.pt", buf.getvalue())
            if self.project.scaling_params:
                zf.writestr(
                    "scaling.json",
                    json.dumps(self.project.scaling_params, indent=2),
                )
            if self.project.bounding_params:
                zf.writestr(
                    "bounding.json",
                    json.dumps(self.project.bounding_params, indent=2),
                )
            zf.writestr(
                "training_config.json",
                json.dumps(self.project.training_config, indent=2),
            )
            if self.project.history:
                zf.writestr(
                    "history.json",
                    json.dumps(self.project.history, indent=2),
                )
        logger.info("Модель экспортирована: %s", path)

    def get_summary(self) -> Dict:
        """Краткая сводка по проекту (для интерфейса)."""
        if self.project is None:
            return {}
        p = self.project
        return {
            "name": p.metadata.name,
            "version": p.metadata.version,
            "problem_type": p.metadata.problem_type,
            "created": p.metadata.created,
            "modified": p.metadata.modified,
            "n_layers": len(p.architecture.get("layers", [])),
            "architecture": p.architecture,
            "training_config": p.training_config,
            "has_data": self.data is not None,
            "data_shape": self.data.shape if self.data is not None else None,
            "target_columns": p.data_reference.target_columns,
            "history_epochs": len(p.history.get("train_loss", [])),
        }
