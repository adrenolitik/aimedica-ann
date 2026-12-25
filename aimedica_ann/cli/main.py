"""
Командная строка (CLI) «aimedica-ann».

Команды:
  train    — обучение новой модели
  predict  — предсказание по обученной модели
  info     — сведения о модели
  convert  — экспорт в PyTorch / ONNX
  gui      — запуск графического редактора
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

from ..core.engine import (
    NeuralEngine, NetworkArchitecture, create_mlp_architecture,
    ActivationFunction, LossFunction, TrainingAlgorithm,
)
from ..data.reader import DataReader, split_data
from ..data.project import ProjectManager

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def cmd_train(args) -> int:
    """Обучить новую модель."""
    logger.info("Загрузка данных: %s", args.data)
    df, info = DataReader.read(args.data)

    targets = args.targets or info.target_columns
    if not targets:
        logger.error(
            "Не указаны целевые столбцы. Используйте --targets или добавьте столбец 'target'."
        )
        return 1
    if any(t not in df.columns for t in targets):
        missing = [t for t in targets if t not in df.columns]
        logger.error("Столбцы не найдены в данных: %s", ", ".join(missing))
        return 1

    input_columns = [c for c in df.columns if c not in targets]

    if args.architecture:
        with open(args.architecture, encoding="utf-8") as f:
            arch = NetworkArchitecture.from_dict(json.load(f))
    else:
        arch = create_mlp_architecture(
            input_size=len(input_columns),
            hidden_sizes=args.hidden,
            output_size=len(targets),
            activation=ActivationFunction(args.activation),
            dropout=args.dropout,
            scaling_method=args.scaling,
            probabilistic=args.probabilistic,
        )

    engine = NeuralEngine(arch, device=args.device)
    engine.configure_training(
        loss=LossFunction(args.loss),
        algorithm=TrainingAlgorithm(args.algorithm),
        learning_rate=args.lr,
    )

    splits = split_data(
        df, targets,
        test_size=args.test_split,
        val_size=args.val_split,
        random_state=args.seed,
    )

    import torch
    from torch.utils.data import TensorDataset, DataLoader

    def to_loader(part):
        X, y = splits[part]
        ds = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
        )
        return DataLoader(
            ds, batch_size=args.batch,
            shuffle=(part == "train"),
        )

    train_loader = to_loader("train")
    val_loader = to_loader("val")

    logger.info("Начало обучения...")
    history = engine.fit(
        train_loader, val_loader,
        epochs=args.epochs,
        early_stopping=args.early_stop,
        verbose=True,
    )

    output = args.output or "model.ndproj"
    pm = ProjectManager()
    pm.create_new(
        name=args.name or "Модель из CLI",
        architecture=arch.to_dict(),
        training_config=engine.training_config,
        data=df,
        target_columns=targets,
        problem_type="classification" if args.probabilistic else "regression",
    )
    pm.project.history = history
    pm.project.scaling_params = (
        engine.model.scaling_params.to_dict() if engine.model.scaling_params else None
    )
    pm.project.bounding_params = (
        engine.model.bounding_params.to_dict() if engine.model.bounding_params else None
    )
    pm.save(output, engine=engine)

    logger.info("Модель сохранена: %s", output)
    return 0


def cmd_predict(args) -> int:
    """Сделать предсказание обученной моделью."""
    logger.info("Загрузка модели: %s", args.model)
    engine = NeuralEngine.load(args.model, device=args.device)

    logger.info("Загрузка данных: %s", args.data)
    df, info = DataReader.read(args.data)

    input_cols = (
        [c for c in df.columns if c not in args.targets]
        if args.targets else info.input_columns
    )
    if not input_cols:
        input_cols = [c for c in df.columns if c != "target"]

    X = df[input_cols].values
    logger.info("Предсказание...")
    pred = engine.predict(X)

    out_df = df.copy()
    if pred.ndim == 1:
        out_df["prediction"] = pred
    elif pred.shape[1] == 1:
        out_df["prediction"] = pred.ravel()
    else:
        for i in range(pred.shape[1]):
            out_df[f"prediction_{i}"] = pred[:, i]

    output = args.output or "predictions.csv"
    out_df.to_csv(output, index=False)
    logger.info("Результаты сохранены: %s", output)
    return 0


def cmd_info(args) -> int:
    """Показать сведения о модели."""
    engine = NeuralEngine.load(args.model, device=args.device)

    print("=== Сведения о модели ===")
    print(f"Устройство: {engine.device}")
    print("Архитектура:")
    for i, layer in enumerate(engine.architecture.layers):
        print(
            f"  {i + 1}. {layer.name} ({layer.type}): "
            f"{layer.input_size} -> {layer.output_size}, "
            f"активация={layer.activation.value}"
        )

    print("\nПараметры обучения:")
    for k, v in engine.training_config.items():
        print(f"  {k}: {v}")

    total = sum(p.numel() for p in engine.model.parameters())
    trainable = sum(p.numel() for p in engine.model.parameters() if p.requires_grad)
    print(f"\nПараметров: {total:,} всего, {trainable:,} обучаемых")

    if engine.history.get("train_loss"):
        print(f"\nИстория обучения: {len(engine.history['train_loss'])} эпох")
        print(f"  Потеря (обуч.) в конце: {engine.history['train_loss'][-1]:.6f}")
        if engine.history.get("val_loss"):
            print(f"  Потеря (вал.) в конце: {engine.history['val_loss'][-1]:.6f}")
    return 0


def cmd_convert(args) -> int:
    """Экспорт модели в форматы PyTorch (.pt) или ONNX (.onnx)."""
    engine = NeuralEngine.load(args.model, device=args.device)

    if args.output.endswith((".pt", ".pth")):
        import torch
        torch.save(engine.model.state_dict(), args.output)
        print(f"Веса экспортированы: {args.output}")
    elif args.output.endswith(".onnx"):
        import torch
        in_size = engine.architecture.layers[0].input_size
        dummy = torch.randn(1, in_size)
        torch.onnx.export(
            engine.model, dummy, args.output,
            input_names=["input"], output_names=["output"],
            dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
            opset_version=13,
        )
        print(f"ONNX экспортирован: {args.output}")
    else:
        print(f"Неподдерживаемый формат вывода: {args.output}")
        return 1
    return 0


def cmd_gui(args) -> int:
    """Запустить графический редактор."""
    from ..gui.main_window import main as gui_main
    return gui_main()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aimedica-ann",
        description="Aimedica ANN — проектирование и обучение нейронных сетей",
    )
    sub = parser.add_subparsers(dest="command", help="Команды")

    # --- train ---
    p = sub.add_parser("train", help="Обучить новую модель")
    p.add_argument("data", help="Путь к файлу с обучающими данными")
    p.add_argument("--targets", nargs="+", help="Имена целевых столбцов")
    p.add_argument("--architecture", help="Путь к JSON-файлу архитектуры")
    p.add_argument("--hidden", nargs="+", type=int, default=[32, 16],
                   help="Размеры скрытых слоёв (по умолчанию: 32 16)")
    p.add_argument("--activation", default="tanh",
                   choices=[a.value for a in ActivationFunction],
                   help="Функция активации скрытых слоёв")
    p.add_argument("--dropout", type=float, default=0.0, help="Вероятность dropout")
    p.add_argument("--scaling", default="mean_std",
                   choices=["mean_std", "min_max", "none"],
                   help="Способ масштабирования входов")
    p.add_argument("--probabilistic", action="store_true",
                   help="Вероятностный (классификационный) выход")
    p.add_argument("--loss", default="mse",
                   choices=[l.value for l in LossFunction],
                   help="Функция потерь")
    p.add_argument("--algorithm", default="adam",
                   choices=[a.value for a in TrainingAlgorithm],
                   help="Алгоритм обучения")
    p.add_argument("--lr", type=float, default=0.001, help="Скорость обучения")
    p.add_argument("--batch", type=int, default=32, help="Размер мини-пакета")
    p.add_argument("--epochs", type=int, default=100, help="Максимум эпох")
    p.add_argument("--early-stop", type=int, default=20,
                   help="Терпение ранней остановки")
    p.add_argument("--test-split", type=float, default=0.2, help="Доля тестовой выборки")
    p.add_argument("--val-split", type=float, default=0.1, help="Доля валидационной выборки")
    p.add_argument("--seed", type=int, default=42, help="Случайное зерно")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("-o", "--output", help="Путь для сохранения модели (.ndproj)")
    p.add_argument("--name", help="Название проекта")
    p.set_defaults(func=cmd_train)

    # --- predict ---
    p = sub.add_parser("predict", help="Сделать предсказание")
    p.add_argument("model", help="Путь к файлу модели (.ndproj)")
    p.add_argument("data", help="Путь к файлу входных данных")
    p.add_argument("--targets", nargs="+",
                   help="Целевые столбцы (исключаются из входов)")
    p.add_argument("-o", "--output", help="Путь для сохранения предсказаний")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.set_defaults(func=cmd_predict)

    # --- info ---
    p = sub.add_parser("info", help="Сведения о модели")
    p.add_argument("model", help="Путь к файлу модели")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.set_defaults(func=cmd_info)

    # --- convert ---
    p = sub.add_parser("convert", help="Экспорт модели в другой формат")
    p.add_argument("model", help="Путь к файлу модели")
    p.add_argument("output", help="Путь для сохранения (.pt или .onnx)")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.set_defaults(func=cmd_convert)

    # --- gui ---
    p = sub.add_parser("gui", help="Запустить графический редактор")
    p.set_defaults(func=cmd_gui)

    return parser


def _configure_stdio():
    """UTF-8 для перенаправленного вывода (в консоли Windows и так работает)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream is not None and not stream.isatty():
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def main(argv=None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
