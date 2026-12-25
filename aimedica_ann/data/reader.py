"""
Чтение и предобработка данных (аналог neuralreader.exe).

Поддерживаются форматы: CSV, TSV, Excel, JSON, Parquet, HDF5, ARFF, NPZ,
а также проекты Neural Designer (.ndp) и собственный формат .ndproj.
"""

from __future__ import annotations

import logging
import zipfile
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Безопасный парсер XML (защита от XXE и «billion laughs»)
try:
    from defusedxml import ElementTree as SafeET
except ImportError:  # pragma: no cover
    import xml.etree.ElementTree as SafeET

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataFormat(Enum):
    """Поддерживаемые форматы данных."""
    CSV = "csv"
    TSV = "tsv"
    EXCEL = "excel"
    JSON = "json"
    PARQUET = "parquet"
    HDF5 = "hdf5"
    SQL = "sql"
    NDP = "ndp"
    NDPROJ = "ndproj"
    ARFF = "arff"
    NPZ = "npz"


@dataclass
class ColumnInfo:
    """Метаданные одного столбца."""
    name: str
    dtype: str
    role: str = "input"          # input | target | weight | unused
    missing_count: int = 0
    unique_count: int = 0
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    mean_val: Optional[float] = None
    std_val: Optional[float] = None
    categories: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "ColumnInfo":
        return cls(**data)


@dataclass
class DatasetInfo:
    """Полные метаданные набора данных."""
    name: str
    n_rows: int
    n_cols: int
    columns: List[ColumnInfo] = field(default_factory=list)
    target_columns: List[str] = field(default_factory=list)
    input_columns: List[str] = field(default_factory=list)
    weight_column: Optional[str] = None
    format: DataFormat = DataFormat.CSV
    source_path: Optional[str] = None

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "columns": [c.to_dict() for c in self.columns],
            "target_columns": self.target_columns,
            "input_columns": self.input_columns,
            "weight_column": self.weight_column,
            "format": self.format.value,
            "source_path": self.source_path,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "DatasetInfo":
        data = dict(data)
        data["columns"] = [ColumnInfo.from_dict(c) for c in data.get("columns", [])]
        data["format"] = DataFormat(data["format"])
        return cls(**data)


class DataReader:
    """Универсальный читатель данных с автоопределением формата."""

    @staticmethod
    def read(filepath: Union[str, Path], **kwargs) -> Tuple[pd.DataFrame, DatasetInfo]:
        """Прочитать файл и вернуть (DataFrame, метаданные)."""
        path = Path(filepath)
        fmt = DataReader._detect_format(path)
        readers = {
            DataFormat.CSV: DataReader._read_csv,
            DataFormat.TSV: DataReader._read_tsv,
            DataFormat.EXCEL: DataReader._read_excel,
            DataFormat.JSON: DataReader._read_json,
            DataFormat.PARQUET: DataReader._read_parquet,
            DataFormat.HDF5: DataReader._read_hdf5,
            DataFormat.ARFF: DataReader._read_arff,
            DataFormat.NPZ: DataReader._read_npz,
            DataFormat.NDP: DataReader._read_ndp,
            DataFormat.NDPROJ: DataReader._read_ndproj,
        }
        df = readers.get(fmt, DataReader._read_csv)(path, **kwargs)
        info = DataReader._analyze_dataframe(df, path.name, fmt, str(path))
        return df, info

    @staticmethod
    def _detect_format(path: Path) -> DataFormat:
        mapping = {
            ".csv": DataFormat.CSV,
            ".tsv": DataFormat.TSV,
            ".txt": DataFormat.CSV,
            ".xlsx": DataFormat.EXCEL,
            ".xls": DataFormat.EXCEL,
            ".json": DataFormat.JSON,
            ".parquet": DataFormat.PARQUET,
            ".pq": DataFormat.PARQUET,
            ".h5": DataFormat.HDF5,
            ".hdf5": DataFormat.HDF5,
            ".arff": DataFormat.ARFF,
            ".npz": DataFormat.NPZ,
            ".ndp": DataFormat.NDP,
            ".ndproj": DataFormat.NDPROJ,
        }
        return mapping.get(path.suffix.lower(), DataFormat.CSV)

    @staticmethod
    def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
        return pd.read_csv(path, **kwargs)

    @staticmethod
    def _read_tsv(path: Path, **kwargs) -> pd.DataFrame:
        return pd.read_csv(path, sep="\t", **kwargs)

    @staticmethod
    def _read_excel(path: Path, **kwargs) -> pd.DataFrame:
        return pd.read_excel(path, **kwargs)

    @staticmethod
    def _read_json(path: Path, **kwargs) -> pd.DataFrame:
        return pd.read_json(path, **kwargs)

    @staticmethod
    def _read_parquet(path: Path, **kwargs) -> pd.DataFrame:
        return pd.read_parquet(path, **kwargs)

    @staticmethod
    def _read_hdf5(path: Path, **kwargs) -> pd.DataFrame:
        key = kwargs.pop("key", "data")
        return pd.read_hdf(path, key=key, **kwargs)

    @staticmethod
    def _read_arff(path: Path, **kwargs) -> pd.DataFrame:
        from scipy.io import arff
        data, _meta = arff.loadarff(path)
        df = pd.DataFrame(data)
        for col in df.columns:
            if df[col].dtype == object:
                try:
                    df[col] = df[col].str.decode("utf-8")
                except Exception:
                    pass
        return df

    @staticmethod
    def _read_npz(path: Path, **kwargs) -> pd.DataFrame:
        data = np.load(path, allow_pickle=False)
        arrays = [data[k] for k in data.files]
        if len(arrays) == 1:
            return pd.DataFrame(arrays[0])
        if len(arrays) == 2:
            df = pd.DataFrame(arrays[0])
            df["target"] = arrays[1]
            return df
        return pd.DataFrame({k: data[k] for k in data.files})

    @staticmethod
    def _read_ndp(path: Path, **kwargs) -> pd.DataFrame:
        """Чтение оригинального формата Neural Designer (.ndp — ZIP + XML/CSV)."""
        with zipfile.ZipFile(path, "r") as zf:
            for name in zf.namelist():
                if name.endswith((".csv", ".dat")):
                    with zf.open(name) as f:
                        return pd.read_csv(f)
                if name.endswith(".xml"):
                    with zf.open(name) as f:
                        root = SafeET.parse(f).getroot()
                        rows = [
                            {child.tag: child.text for child in elem}
                            for elem in root
                        ]
                        if rows:
                            return pd.DataFrame(rows)
        raise ValueError(f"В файле {path} не найдено читаемых данных")

    @staticmethod
    def _read_ndproj(path: Path, **kwargs) -> pd.DataFrame:
        """Чтение встроенного набора данных из .ndproj."""
        with zipfile.ZipFile(path, "r") as zf:
            if "data.csv" in zf.namelist():
                with zf.open("data.csv") as f:
                    return pd.read_csv(f)
        raise ValueError(f"В файле {path} отсутствует data.csv")

    @staticmethod
    def _analyze_dataframe(df: pd.DataFrame, name: str, fmt: DataFormat,
                           source_path: str) -> DatasetInfo:
        columns: List[ColumnInfo] = []
        for col in df.columns:
            s = df[col]
            low = str(col).lower()
            role = "input"
            if low in {"target", "label", "class", "y", "output", "цель"}:
                role = "target"
            elif low in {"weight", "sample_weight", "вес"}:
                role = "weight"

            ci = ColumnInfo(
                name=str(col),
                dtype=str(s.dtype),
                role=role,
                missing_count=int(s.isna().sum()),
                unique_count=int(s.nunique()),
            )
            if pd.api.types.is_numeric_dtype(s):
                ci.min_val = float(s.min())
                ci.max_val = float(s.max())
                ci.mean_val = float(s.mean())
                ci.std_val = float(s.std())
            else:
                ci.categories = [str(v) for v in s.dropna().unique()[:100]]
            columns.append(ci)

        return DatasetInfo(
            name=name,
            n_rows=len(df),
            n_cols=len(df.columns),
            columns=columns,
            target_columns=[c.name for c in columns if c.role == "target"],
            input_columns=[c.name for c in columns if c.role == "input"],
            weight_column=next((c.name for c in columns if c.role == "weight"), None),
            format=fmt,
            source_path=source_path,
        )


# --------------------------------------------------------------------------
# Предобработка
# --------------------------------------------------------------------------

class StandardScaler:
    """Стандартизация числовых признаков (среднее 0, отклонение 1)."""

    def __init__(self, columns: Optional[List[str]] = None):
        self.columns = columns
        self.means: Dict[str, float] = {}
        self.stds: Dict[str, float] = {}

    def fit(self, df: pd.DataFrame):
        cols = self.columns or list(df.select_dtypes(include=[np.number]).columns)
        for c in cols:
            self.means[c] = float(df[c].mean())
            sd = float(df[c].std())
            self.stds[c] = sd if sd != 0 else 1.0

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for c in self.means:
            if c in out.columns:
                out[c] = (out[c] - self.means[c]) / self.stds[c]
        return out

    def get_params(self) -> Dict:
        return {"means": self.means, "stds": self.stds}


class MinMaxScaler:
    """Масштабирование признаков в заданный диапазон."""

    def __init__(self, columns: Optional[List[str]] = None,
                 feature_range: Tuple[float, float] = (0, 1)):
        self.columns = columns
        self.feature_range = feature_range
        self.mins: Dict[str, float] = {}
        self.maxs: Dict[str, float] = {}

    def fit(self, df: pd.DataFrame):
        cols = self.columns or list(df.select_dtypes(include=[np.number]).columns)
        for c in cols:
            self.mins[c] = float(df[c].min())
            self.maxs[c] = float(df[c].max())

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        a, b = self.feature_range
        out = df.copy()
        for c in self.mins:
            if c not in out.columns:
                continue
            rng = self.maxs[c] - self.mins[c]
            if rng > 0:
                out[c] = a + (out[c] - self.mins[c]) * (b - a) / rng
            else:
                out[c] = a
        return out

    def get_params(self) -> Dict:
        return {"mins": self.mins, "maxs": self.maxs,
                "feature_range": self.feature_range}


class LabelEncoder:
    """Кодирование категориальных значений целыми числами."""

    def __init__(self, columns: Optional[List[str]] = None):
        self.columns = columns
        self.mappings: Dict[str, Dict[Any, int]] = {}

    def fit(self, df: pd.DataFrame):
        cols = self.columns or list(
            df.select_dtypes(include=["object", "category"]).columns
        )
        for c in cols:
            self.mappings[c] = {v: i for i, v in enumerate(df[c].dropna().unique())}

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for c, mp in self.mappings.items():
            if c in out.columns:
                out[c] = out[c].map(mp)
        return out

    def get_params(self) -> Dict:
        return {"mappings": self.mappings}


class MissingValueHandler:
    """Заполнение пропусков."""

    def __init__(self, strategy: str = "mean",
                 columns: Optional[List[str]] = None,
                 fill_value: Any = None):
        self.strategy = strategy      # mean | median | mode | constant | drop
        self.columns = columns
        self.fill_value = fill_value
        self.fill_values: Dict[str, Any] = {}

    def fit(self, df: pd.DataFrame):
        cols = self.columns or [
            c for c in df.columns if df[c].isna().any()
        ]
        for c in cols:
            if self.strategy == "mean" and pd.api.types.is_numeric_dtype(df[c]):
                self.fill_values[c] = float(df[c].mean())
            elif self.strategy == "median" and pd.api.types.is_numeric_dtype(df[c]):
                self.fill_values[c] = float(df[c].median())
            elif self.strategy == "mode":
                mode = df[c].mode()
                self.fill_values[c] = mode.iloc[0] if not mode.empty else None
            elif self.strategy == "constant":
                self.fill_values[c] = self.fill_value

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if self.strategy == "drop":
            cols = self.columns or [c for c in out.columns if out[c].isna().any()]
            return out.dropna(subset=cols)
        for c, v in self.fill_values.items():
            if c in out.columns:
                out[c] = out[c].fillna(v)
        return out

    def get_params(self) -> Dict:
        return {"fill_values": self.fill_values, "strategy": self.strategy}


class DataPreprocessor:
    """Конвейер предобработки."""

    def __init__(self):
        self.steps: List[Dict] = []
        self.fitted_params: Dict[str, Dict] = {}

    def add_step(self, name: str, step):
        """Добавить шаг предобработки."""
        self.steps.append({"name": name, "step": step})

    def fit(self, df: pd.DataFrame) -> "DataPreprocessor":
        for s in self.steps:
            if hasattr(s["step"], "fit"):
                s["step"].fit(df)
                self.fitted_params[s["name"]] = s["step"].get_params()
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for s in self.steps:
            out = s["step"].transform(out)
        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


def split_data(df: pd.DataFrame, target_columns: List[str],
               test_size: float = 0.2, val_size: float = 0.1,
               random_state: int = 42, stratify: Optional[str] = None
               ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Разбить данные на обучающую, валидационную и тестовую выборки."""
    from sklearn.model_selection import train_test_split

    X = df.drop(columns=target_columns).values
    y = df[target_columns].values

    strat_col = df[stratify] if stratify and stratify in df.columns else None

    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=strat_col
    )

    val_ratio = val_size / (1 - test_size) if test_size < 1 else 0.1
    strat_tmp = strat_col.iloc[:len(X_tmp)] if strat_col is not None else None

    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tmp, y_tmp, test_size=val_ratio,
        random_state=random_state, stratify=strat_tmp,
    )

    return {
        "train": (X_tr, y_tr),
        "val": (X_va, y_va),
        "test": (X_test, y_test),
    }
