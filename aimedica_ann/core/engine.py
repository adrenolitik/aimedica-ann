"""
Ядро нейросетевого движка (аналог neuralengine.exe).

Реализует архитектуру, совместимую по смыслу с OpenNN:
  Масштабирование → Слои перцептронов → Ограничение выхода → Выход
Вычисления выполняются на PyTorch (CPU / CUDA / MPS).
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Функции активации
# --------------------------------------------------------------------------

class ActivationFunction(Enum):
    """Функции активации (соответствуют набору OpenNN)."""
    LINEAR = "linear"
    LOGISTIC = "logistic"        # сигмоида
    TANH = "tanh"
    RELU = "relu"
    LEAKY_RELU = "leaky_relu"
    ELU = "elu"
    SELU = "selu"
    SOFTPLUS = "softplus"
    SWISH = "swish"
    GAUSSIAN = "gaussian"
    SIN = "sin"
    COS = "cos"

    def to_torch(self) -> nn.Module:
        """Преобразовать в модуль PyTorch."""
        mapping = {
            ActivationFunction.LINEAR: nn.Identity,
            ActivationFunction.LOGISTIC: nn.Sigmoid,
            ActivationFunction.TANH: nn.Tanh,
            ActivationFunction.RELU: nn.ReLU,
            ActivationFunction.LEAKY_RELU: lambda: nn.LeakyReLU(0.01),
            ActivationFunction.ELU: nn.ELU,
            ActivationFunction.SELU: nn.SELU,
            ActivationFunction.SOFTPLUS: nn.Softplus,
            ActivationFunction.SWISH: nn.SiLU,
            ActivationFunction.GAUSSIAN: lambda: GaussianActivation(),
            ActivationFunction.SIN: lambda: SinActivation(),
            ActivationFunction.COS: lambda: CosActivation(),
        }
        return mapping[self]()


class GaussianActivation(nn.Module):
    """Гауссова активация: exp(-x^2)."""
    def forward(self, x):
        return torch.exp(-x ** 2)


class SinActivation(nn.Module):
    """Синусная активация."""
    def forward(self, x):
        return torch.sin(x)


class CosActivation(nn.Module):
    """Косинусная активация."""
    def forward(self, x):
        return torch.cos(x)


# --------------------------------------------------------------------------
# Функции потерь
# --------------------------------------------------------------------------

class LossFunction(Enum):
    """Функции потерь (соответствуют набору OpenNN)."""
    MSE = "mse"
    MAE = "mae"
    CROSS_ENTROPY = "cross_entropy"
    BINARY_CROSS_ENTROPY = "bce"
    HUBER = "huber"
    SMOOTH_L1 = "smooth_l1"
    POISSON = "poisson"
    COSINE_EMBEDDING = "cosine"

    def to_torch(self, **kwargs) -> nn.Module:
        """Преобразовать в модуль потерь PyTorch."""
        mapping = {
            LossFunction.MSE: nn.MSELoss,
            LossFunction.MAE: nn.L1Loss,
            LossFunction.CROSS_ENTROPY: nn.CrossEntropyLoss,
            LossFunction.BINARY_CROSS_ENTROPY: nn.BCEWithLogitsLoss,
            LossFunction.HUBER: lambda: nn.HuberLoss(delta=kwargs.get("delta", 1.0)),
            LossFunction.SMOOTH_L1: nn.SmoothL1Loss,
            LossFunction.POISSON: nn.PoissonNLLLoss,
            LossFunction.COSINE_EMBEDDING: nn.CosineEmbeddingLoss,
        }
        return mapping[self](**kwargs)


# --------------------------------------------------------------------------
# Алгоритмы обучения
# --------------------------------------------------------------------------

class TrainingAlgorithm(Enum):
    """Алгоритмы обучения."""
    GRADIENT_DESCENT = "gradient_descent"
    CONJUGATE_GRADIENT = "conjugate_gradient"
    QUASI_NEWTON = "quasi_newton"
    LEVENBERG_MARQUARDT = "levenberg_marquardt"
    STOCHASTIC_GRADIENT = "sgd"
    ADAM = "adam"
    ADAMW = "adamw"
    RMSPROP = "rmsprop"

    def create_optimizer(self, params, lr: float = 0.01, **kwargs):
        """Создать оптимизатор."""
        if self is TrainingAlgorithm.GRADIENT_DESCENT:
            return optim.SGD(params, lr=lr, **kwargs)
        if self in (TrainingAlgorithm.CONJUGATE_GRADIENT,
                    TrainingAlgorithm.QUASI_NEWTON,
                    TrainingAlgorithm.LEVENBERG_MARQUARDT):
            return optim.LBFGS(params, lr=lr, **kwargs)
        if self is TrainingAlgorithm.STOCHASTIC_GRADIENT:
            return optim.SGD(params, lr=lr, momentum=0.9, **kwargs)
        if self is TrainingAlgorithm.ADAM:
            return optim.Adam(params, lr=lr, **kwargs)
        if self is TrainingAlgorithm.ADAMW:
            return optim.AdamW(params, lr=lr, **kwargs)
        if self is TrainingAlgorithm.RMSPROP:
            return optim.RMSprop(params, lr=lr, **kwargs)
        raise ValueError(f"Неизвестный алгоритм: {self}")


# --------------------------------------------------------------------------
# Описание архитектуры сети
# --------------------------------------------------------------------------

@dataclass
class LayerConfig:
    """Конфигурация одного слоя сети."""
    name: str
    type: str                       # "scaling" | "perceptron" | "bounding" | "probabilistic"
    input_size: int
    output_size: int
    activation: ActivationFunction = ActivationFunction.TANH
    use_bias: bool = True
    dropout: float = 0.0
    batch_norm: bool = False

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "type": self.type,
            "input_size": self.input_size,
            "output_size": self.output_size,
            "activation": self.activation.value,
            "use_bias": self.use_bias,
            "dropout": self.dropout,
            "batch_norm": self.batch_norm,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "LayerConfig":
        data = dict(data)
        data["activation"] = ActivationFunction(data.get("activation", "tanh"))
        return cls(**data)


@dataclass
class ScalingParams:
    """Параметры слоя масштабирования входов."""
    method: str = "mean_std"        # none | mean_std | min_max
    means: List[float] = field(default_factory=list)
    stds: List[float] = field(default_factory=list)
    mins: List[float] = field(default_factory=list)
    maxs: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "ScalingParams":
        return cls(**data)


@dataclass
class BoundingParams:
    """Параметры слоя ограничения выхода."""
    lower_bounds: List[float] = field(default_factory=list)
    upper_bounds: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "BoundingParams":
        return cls(**data)


@dataclass
class NetworkArchitecture:
    """Полное описание архитектуры нейронной сети."""
    layers: List[LayerConfig] = field(default_factory=list)
    scaling: Optional[ScalingParams] = None
    bounding: Optional[BoundingParams] = None
    probabilistic_output: bool = False

    def to_dict(self) -> Dict:
        return {
            "layers": [l.to_dict() for l in self.layers],
            "scaling": self.scaling.to_dict() if self.scaling else None,
            "bounding": self.bounding.to_dict() if self.bounding else None,
            "probabilistic_output": self.probabilistic_output,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "NetworkArchitecture":
        data = dict(data)
        data["layers"] = [LayerConfig.from_dict(l) for l in data.get("layers", [])]
        if data.get("scaling"):
            data["scaling"] = ScalingParams.from_dict(data["scaling"])
        if data.get("bounding"):
            data["bounding"] = BoundingParams.from_dict(data["bounding"])
        return cls(**data)


# --------------------------------------------------------------------------
# Специализированные слои
# --------------------------------------------------------------------------

class ScalingLayer(nn.Module):
    """Слой масштабирования (нормализации) входных признаков."""

    def __init__(self, input_size: int, params: Optional[ScalingParams] = None):
        super().__init__()
        self.input_size = input_size
        self.params = params or ScalingParams()
        self.register_buffer("means", torch.zeros(input_size))
        self.register_buffer("stds", torch.ones(input_size))
        self.register_buffer("mins", torch.zeros(input_size))
        self.register_buffer("maxs", torch.ones(input_size))
        self._load_from_params()

    def _load_from_params(self):
        p = self.params
        if len(p.means) == self.input_size:
            self.means.data = torch.tensor(p.means, dtype=torch.float32)
        if len(p.stds) == self.input_size:
            self.stds.data = torch.tensor(p.stds, dtype=torch.float32)
        if len(p.mins) == self.input_size:
            self.mins.data = torch.tensor(p.mins, dtype=torch.float32)
        if len(p.maxs) == self.input_size:
            self.maxs.data = torch.tensor(p.maxs, dtype=torch.float32)

    def fit(self, x: torch.Tensor):
        """Вычислить параметры масштабирования по данным."""
        if self.params.method == "mean_std":
            self.means.data = x.mean(dim=0)
            self.stds.data = x.std(dim=0).clamp(min=1e-8)
        elif self.params.method == "min_max":
            self.mins.data = x.min(dim=0).values
            self.maxs.data = x.max(dim=0).values
        self._sync_params()

    def _sync_params(self):
        self.params.means = self.means.tolist()
        self.params.stds = self.stds.tolist()
        self.params.mins = self.mins.tolist()
        self.params.maxs = self.maxs.tolist()

    def forward(self, x):
        if self.params.method == "mean_std":
            return (x - self.means) / self.stds
        if self.params.method == "min_max":
            rng = (self.maxs - self.mins).clamp(min=1e-8)
            return 2 * (x - self.mins) / rng - 1
        return x

    def inverse_transform(self, x):
        """Обратное преобразование (для интерпретации выходов)."""
        if self.params.method == "mean_std":
            return x * self.stds + self.means
        if self.params.method == "min_max":
            rng = (self.maxs - self.mins).clamp(min=1e-8)
            return (x + 1) * rng / 2 + self.mins
        return x


class BoundingLayer(nn.Module):
    """Слой ограничения значений выхода заданным диапазоном."""

    def __init__(self, output_size: int, params: Optional[BoundingParams] = None):
        super().__init__()
        self.output_size = output_size
        self.params = params or BoundingParams()
        self.register_buffer("lower", torch.full((output_size,), -float("inf")))
        self.register_buffer("upper", torch.full((output_size,), float("inf")))
        if len(self.params.lower_bounds) == output_size:
            self.lower.data = torch.tensor(self.params.lower_bounds, dtype=torch.float32)
        if len(self.params.upper_bounds) == output_size:
            self.upper.data = torch.tensor(self.params.upper_bounds, dtype=torch.float32)

    def forward(self, x):
        return torch.clamp(x, self.lower, self.upper)


class ProbabilisticLayer(nn.Module):
    """Выходной слой для классификации (softmax применяется в NeuralNetwork)."""
    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        self.linear = nn.Linear(input_size, output_size)

    def forward(self, x):
        return self.linear(x)


# --------------------------------------------------------------------------
# Нейронная сеть
# --------------------------------------------------------------------------

class NeuralNetwork(nn.Module):
    """Нейронная сеть, собранная по описанию архитектуры."""

    def __init__(self, architecture: NetworkArchitecture):
        super().__init__()
        self.architecture = architecture
        self.scaling_params = architecture.scaling
        self.bounding_params = architecture.bounding
        self.probabilistic = architecture.probabilistic_output

        self.layers = nn.ModuleList([self._build_layer(c) for c in architecture.layers])
        self.output_activation = nn.Softmax(dim=1) if self.probabilistic else None

    def _build_layer(self, config: LayerConfig) -> nn.Module:
        if config.type == "scaling":
            return ScalingLayer(config.input_size, self.scaling_params)
        if config.type == "perceptron":
            parts: List[nn.Module] = [
                nn.Linear(config.input_size, config.output_size, bias=config.use_bias)
            ]
            if config.batch_norm:
                parts.append(nn.BatchNorm1d(config.output_size))
            if config.activation is not ActivationFunction.LINEAR:
                parts.append(config.activation.to_torch())
            if config.dropout > 0:
                parts.append(nn.Dropout(config.dropout))
            return nn.Sequential(*parts)
        if config.type == "bounding":
            return BoundingLayer(config.output_size, self.bounding_params)
        if config.type == "probabilistic":
            return ProbabilisticLayer(config.input_size, config.output_size)
        raise ValueError(f"Неизвестный тип слоя: {config.type}")

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        if self.probabilistic and self.output_activation is not None:
            x = self.output_activation(x)
        return x


# --------------------------------------------------------------------------
# Движок обучения и предсказания
# --------------------------------------------------------------------------

def _to_serializable(obj):
    """Преобразовать numpy/torch типы в JSON-совместимые."""
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy().tolist()
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    return obj


class NeuralEngine:
    """Высокоуровневый движок: обучение, предсказание, сохранение/загрузка."""

    def __init__(self, architecture: Optional[NetworkArchitecture] = None,
                 device: str = "auto"):
        self.device = self._resolve_device(device)
        self.architecture = architecture
        self.model: Optional[NeuralNetwork] = None
        self.optimizer = None
        self.loss_fn: Optional[nn.Module] = None
        self.scheduler = None
        self.history: Dict[str, list] = {
            "train_loss": [], "val_loss": [],
            "train_metrics": [], "val_metrics": [],
        }
        self.training_config: Dict = {}
        self._best_state: Optional[Dict[str, torch.Tensor]] = None
        if architecture:
            self.build_model(architecture)

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(device)

    def build_model(self, architecture: NetworkArchitecture):
        """Построить модель по архитектуре."""
        self.architecture = architecture
        self.model = NeuralNetwork(architecture).to(self.device)
        n_params = sum(p.numel() for p in self.model.parameters())
        logger.info("Модель построена на %s: %d параметров", self.device, n_params)

    def configure_training(self, loss: LossFunction = LossFunction.MSE,
                           algorithm: TrainingAlgorithm = TrainingAlgorithm.ADAM,
                           learning_rate: float = 0.001,
                           **kwargs):
        """Настроить стратегию обучения."""
        if self.model is None:
            raise RuntimeError("Модель не построена. Вызовите build_model().")

        self.loss_fn = loss.to_torch(**kwargs)
        self.optimizer = algorithm.create_optimizer(
            self.model.parameters(), lr=learning_rate
        )
        self.training_config = {
            "loss": loss.value,
            "algorithm": algorithm.value,
            "learning_rate": learning_rate,
        }
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=10
        )

    def prepare_data(self, X: np.ndarray, y: np.ndarray,
                     val_split: float = 0.2,
                     batch_size: int = 32,
                     shuffle: bool = True):
        """Подготовить загрузчики train/val и подогнать масштабирование."""
        if self.model is not None and self.architecture and self.architecture.scaling:
            if self.model.layers and isinstance(self.model.layers[0], ScalingLayer):
                self.model.layers[0].fit(torch.tensor(X, dtype=torch.float32))

        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32 if y.dtype.kind == "f" else torch.long)

        n = len(X)
        idx = np.random.permutation(n) if shuffle else np.arange(n)
        split = int(n * (1 - val_split))
        tr_idx, va_idx = idx[:split], idx[split:]

        tr_ds = torch.utils.data.TensorDataset(X_t[tr_idx], y_t[tr_idx])
        va_ds = torch.utils.data.TensorDataset(X_t[va_idx], y_t[va_idx])

        return (
            torch.utils.data.DataLoader(tr_ds, batch_size=batch_size, shuffle=shuffle),
            torch.utils.data.DataLoader(va_ds, batch_size=batch_size, shuffle=False),
        )

    def _train_epoch(self, loader) -> Dict[str, float]:
        self.model.train()
        total = 0.0
        for X_b, y_b in loader:
            X_b, y_b = X_b.to(self.device), y_b.to(self.device)

            def closure():
                self.optimizer.zero_grad()
                out = self.model(X_b)
                loss = self.loss_fn(out, y_b)
                loss.backward()
                return loss

            loss = self.optimizer.step(closure)
            total += float(loss.item())
        return {"loss": total / max(len(loader), 1)}

    def _validate(self, loader) -> Dict[str, float]:
        self.model.eval()
        total = 0.0
        preds, targets = [], []
        with torch.no_grad():
            for X_b, y_b in loader:
                X_b, y_b = X_b.to(self.device), y_b.to(self.device)
                out = self.model(X_b)
                total += float(self.loss_fn(out, y_b).item())
                preds.append(out.cpu())
                targets.append(y_b.cpu())
        p = torch.cat(preds)
        t = torch.cat(targets)
        return {"loss": total / max(len(loader), 1), **self._metrics(p, t)}

    @staticmethod
    def _metrics(preds: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        m: Dict[str, float] = {}
        p, t = preds.numpy(), targets.numpy()

        if p.shape == t.shape or (p.ndim == 2 and p.shape[1] == 1):
            diff = p - t.reshape(p.shape)
            m["mse"] = float(np.mean(diff ** 2))
            m["mae"] = float(np.mean(np.abs(diff)))
            m["rmse"] = float(np.sqrt(m["mse"]))
            denom = float(np.sum((t - t.mean()) ** 2)) + 1e-8
            m["r2"] = float(1 - np.sum(diff ** 2) / denom)

        if p.ndim == 2 and p.shape[1] > 1:
            pc = np.argmax(p, axis=1)
            tc = t.astype(int).reshape(-1)
            m["accuracy"] = float(np.mean(pc == tc))

        return m

    def fit(self, train_loader, val_loader=None, epochs: int = 100,
            early_stopping: int = 20, verbose: bool = True) -> Dict:
        """Полный цикл обучения с ранней остановкой."""
        best_val = float("inf")
        patience = 0

        for epoch in range(epochs):
            tr = self._train_epoch(train_loader)
            self.history["train_loss"].append(tr["loss"])
            self.history["train_metrics"].append(tr)

            msg = f"Эпоха {epoch + 1}/{epochs} — потеря (обуч.): {tr['loss']:.6f}"

            if val_loader is not None:
                va = self._validate(val_loader)
                self.history["val_loss"].append(va["loss"])
                self.history["val_metrics"].append(va)
                msg += f" — потеря (вал.): {va['loss']:.6f}"
                for k, v in va.items():
                    if k != "loss":
                        msg += f" — {k}: {v:.4f}"

                if self.scheduler is not None:
                    self.scheduler.step(va["loss"])

                if va["loss"] < best_val:
                    best_val = va["loss"]
                    patience = 0
                    self._save_best()
                else:
                    patience += 1
                    if patience >= early_stopping:
                        if verbose:
                            print(f"\nРанняя остановка на эпохе {epoch + 1}")
                        break
            else:
                if tr["loss"] < best_val:
                    best_val = tr["loss"]
                    self._save_best()

            if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
                print(msg)

        self._load_best()
        return self.history

    def _save_best(self):
        self._best_state = {
            k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
        }

    def _load_best(self):
        if self._best_state is not None:
            self.model.load_state_dict(self._best_state)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Предсказание для матрицы признаков."""
        self.model.eval()
        with torch.no_grad():
            xt = torch.tensor(X, dtype=torch.float32).to(self.device)
            return self.model(xt).cpu().numpy()

    # ------------------------- сериализация -------------------------

    def save(self, path: Union[str, Path]):
        """Сохранить модель в формате .ndproj (ZIP: JSON + веса)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(
                "architecture.json",
                json.dumps(_to_serializable(self.architecture.to_dict()), indent=2, ensure_ascii=False),
            )
            buf = io.BytesIO()
            torch.save(self.model.state_dict(), buf)
            zf.writestr("weights.pt", buf.getvalue())
            zf.writestr(
                "training_config.json",
                json.dumps(_to_serializable(self.training_config), indent=2, ensure_ascii=False),
            )
            zf.writestr(
                "history.json",
                json.dumps(_to_serializable(self.history), indent=2, ensure_ascii=False),
            )
            if self.model.scaling_params:
                zf.writestr(
                    "scaling.json",
                    json.dumps(_to_serializable(self.model.scaling_params.to_dict()),
                               indent=2, ensure_ascii=False),
                )
            if self.model.bounding_params:
                zf.writestr(
                    "bounding.json",
                    json.dumps(_to_serializable(self.model.bounding_params.to_dict()),
                               indent=2, ensure_ascii=False),
                )
        logger.info("Модель сохранена: %s", path)

    @classmethod
    def load(cls, path: Union[str, Path], device: str = "auto") -> "NeuralEngine":
        """Загрузить модель из файла .ndproj."""
        path = Path(path)
        engine = cls(device=device)

        with zipfile.ZipFile(path, "r") as zf:
            if "architecture.json" in zf.namelist():
                arch_data = json.loads(zf.read("architecture.json"))
            elif "project.json" in zf.namelist():
                # Файл сохранён как проект (.ndproj с project.json)
                arch_data = json.loads(zf.read("project.json"))["architecture"]
            else:
                raise ValueError(
                    f"В файле {path} нет ни architecture.json, ни project.json"
                )
            arch = NetworkArchitecture.from_dict(arch_data)
            engine.build_model(arch)

            engine.model.load_state_dict(
                # Файл содержит только state_dict тензоров, поэтому weights_only=True безопасен.
                torch.load(io.BytesIO(zf.read("weights.pt")),
                           map_location=engine.device,
                           weights_only=True)
            )

            if "training_config.json" in zf.namelist():
                engine.training_config = json.loads(zf.read("training_config.json"))
                tc = engine.training_config
                engine.configure_training(
                    loss=LossFunction(tc.get("loss", "mse")),
                    algorithm=TrainingAlgorithm(tc.get("algorithm", "adam")),
                    learning_rate=float(tc.get("learning_rate", 0.001)),
                )

            if "history.json" in zf.namelist():
                engine.history = json.loads(zf.read("history.json"))

            if "scaling.json" in zf.namelist():
                sp = ScalingParams.from_dict(json.loads(zf.read("scaling.json")))
                engine.model.scaling_params = sp
                if engine.model.layers and isinstance(engine.model.layers[0], ScalingLayer):
                    engine.model.layers[0].params = sp
                    engine.model.layers[0]._load_from_params()

            if "bounding.json" in zf.namelist():
                bp = BoundingParams.from_dict(json.loads(zf.read("bounding.json")))
                engine.model.bounding_params = bp
                for layer in engine.model.layers:
                    if isinstance(layer, BoundingLayer):
                        if len(bp.lower_bounds) == layer.output_size:
                            layer.lower.data = torch.tensor(bp.lower_bounds, dtype=torch.float32)
                        if len(bp.upper_bounds) == layer.output_size:
                            layer.upper.data = torch.tensor(bp.upper_bounds, dtype=torch.float32)

        logger.info("Модель загружена: %s", path)
        return engine


# --------------------------------------------------------------------------
# Вспомогательная фабрика архитектур
# --------------------------------------------------------------------------

def create_mlp_architecture(input_size: int, hidden_sizes: List[int], output_size: int,
                            activation: ActivationFunction = ActivationFunction.TANH,
                            dropout: float = 0.0,
                            scaling_method: str = "mean_std",
                            probabilistic: bool = False) -> NetworkArchitecture:
    """Создать типовую архитектуру многослойного перцептрона."""
    layers: List[LayerConfig] = [
        LayerConfig("scaling", "scaling", input_size, input_size, ActivationFunction.LINEAR)
    ]

    prev = input_size
    for i, h in enumerate(hidden_sizes):
        layers.append(LayerConfig(
            f"perceptron_{i + 1}", "perceptron", prev, h,
            activation=activation, dropout=dropout,
        ))
        prev = h

    out_act = ActivationFunction.LINEAR if not probabilistic else ActivationFunction.LOGISTIC
    layers.append(LayerConfig("output", "perceptron", prev, output_size, activation=out_act))

    if not probabilistic:
        layers.append(LayerConfig("bounding", "bounding", output_size, output_size,
                                  ActivationFunction.LINEAR))

    return NetworkArchitecture(
        layers=layers,
        scaling=ScalingParams(method=scaling_method),
        probabilistic_output=probabilistic,
    )
