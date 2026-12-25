"""
Графический редактор (аналог neuraleditor.exe).

Использует PySide6 (или PyQt6) и Qt Charts.
Вкладки:
  Данные        — импорт и предпросмотр, назначение ролей столбцов, разбиение
  Сеть          — визуальный редактор архитектуры
  Обучение      — настройка и запуск обучения с прогрессом
  Результаты    — графики обучения, предсказания, сводка модели
"""

from __future__ import annotations

import logging
import sys
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    from PySide6.QtWidgets import (
        QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
        QTabWidget, QTableWidget, QTableWidgetItem, QComboBox, QDoubleSpinBox,
        QSpinBox, QCheckBox, QPushButton, QLabel, QLineEdit, QTextEdit,
        QToolBar, QSplitter, QTreeWidget, QTreeWidgetItem, QGroupBox,
        QFileDialog, QMessageBox, QProgressBar, QApplication, QScrollArea,
        QHeaderView, QMenuBar,
    )
    from PySide6.QtCore import Qt, QThread, Signal
    from PySide6.QtGui import QAction, QKeySequence, QFont, QPainter
    from PySide6.QtCharts import (
        QChart, QChartView, QLineSeries, QScatterSeries, QValueAxis,
        QBarSeries, QBarSet, QBarCategoryAxis,
    )
    QT_BINDING = "PySide6"
except ImportError:
    try:
        from PyQt6.QtWidgets import (  # type: ignore
            QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
            QTabWidget, QTableWidget, QTableWidgetItem, QComboBox, QDoubleSpinBox,
            QSpinBox, QCheckBox, QPushButton, QLabel, QLineEdit, QTextEdit,
            QToolBar, QSplitter, QTreeWidget, QTreeWidgetItem, QGroupBox,
            QFileDialog, QMessageBox, QProgressBar, QApplication, QScrollArea,
            QHeaderView, QMenuBar,
        )
        from PyQt6.QtCore import Qt, QThread, pyqtSignal as Signal  # type: ignore
        from PyQt6.QtGui import QAction, QKeySequence, QFont, QPainter  # type: ignore
        from PyQt6.QtCharts import (  # type: ignore
            QChart, QChartView, QLineSeries, QScatterSeries, QValueAxis,
            QBarSeries, QBarSet, QBarCategoryAxis,
        )
        QT_BINDING = "PyQt6"
    except ImportError:
        QT_BINDING = None
        logger.warning("Не найден PySide6/PyQt6 — GUI недоступен.")

from ..core.engine import (
    NeuralEngine, NetworkArchitecture, LayerConfig,
    ActivationFunction, LossFunction, TrainingAlgorithm,
    create_mlp_architecture,
)
from ..data.reader import DataReader, split_data
from ..data.project import ProjectManager


class TrainingThread(QThread):
    """Поток обучения, не блокирующий интерфейс."""
    epoch_signal = Signal(int, dict)
    finished_signal = Signal(dict)
    error_signal = Signal(str)

    def __init__(self, engine, train_loader, val_loader, epochs, early_stopping):
        super().__init__()
        self.engine = engine
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.epochs = epochs
        self.early_stopping = early_stopping

    def run(self):
        try:
            history = self.engine.fit(
                self.train_loader, self.val_loader,
                epochs=self.epochs,
                early_stopping=self.early_stopping,
                verbose=False,
            )
            self.finished_signal.emit(history)
        except Exception as exc:  # pragma: no cover
            self.error_signal.emit(str(exc))


class DataImportWidget(QWidget):
    """Вкладка «Данные»: импорт, предпросмотр, роли столбцов и разбиение."""

    dataLoaded = Signal(object, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.data = None
        self.info = None
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)

        file_group = QGroupBox("Источник данных")
        row = QHBoxLayout(file_group)
        self.file_path_edit = QLineEdit()
        self.file_path_edit.setPlaceholderText("Выберите файл данных...")
        btn_browse = QPushButton("Обзор...")
        btn_browse.clicked.connect(self.browse_file)
        btn_load = QPushButton("Загрузить")
        btn_load.clicked.connect(self.load_data)
        row.addWidget(self.file_path_edit)
        row.addWidget(btn_browse)
        row.addWidget(btn_load)
        layout.addWidget(file_group)

        preview_group = QGroupBox("Предпросмотр данных")
        pv = QVBoxLayout(preview_group)
        self.preview_table = QTableWidget()
        self.preview_table.setAlternatingRowColors(True)
        pv.addWidget(self.preview_table)
        layout.addWidget(preview_group)

        roles_group = QGroupBox("Роли столбцов")
        rl = QVBoxLayout(roles_group)
        self.roles_table = QTableWidget()
        self.roles_table.setColumnCount(3)
        self.roles_table.setHorizontalHeaderLabels(["Столбец", "Роль", "Тип"])
        rl.addWidget(self.roles_table)
        layout.addWidget(roles_group)

        split_group = QGroupBox("Разбиение выборок")
        form = QFormLayout(split_group)
        self.test_split = QDoubleSpinBox()
        self.test_split.setRange(0, 0.5)
        self.test_split.setValue(0.2)
        self.test_split.setSingleStep(0.05)
        form.addRow("Тестовая:", self.test_split)

        self.val_split = QDoubleSpinBox()
        self.val_split.setRange(0, 0.5)
        self.val_split.setValue(0.1)
        self.val_split.setSingleStep(0.05)
        form.addRow("Валидационная:", self.val_split)

        self.stratify_combo = QComboBox()
        self.stratify_combo.addItem("Нет", None)
        form.addRow("Стратификация:", self.stratify_combo)
        layout.addWidget(split_group)

    def browse_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выберите файл данных", "",
            "Данные (*.csv *.tsv *.txt *.xlsx *.xls *.json *.parquet *.npz *.ndp *.ndproj);;Все файлы (*)",
        )
        if path:
            self.file_path_edit.setText(path)

    def load_data(self):
        path = self.file_path_edit.text().strip()
        if not path:
            return
        try:
            df, info = DataReader.read(path)
            self.data = df
            self.info = info
            self.update_preview()
            self.update_roles()
            self.dataLoaded.emit(df, info)
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка", f"Не удалось загрузить данные: {exc}")

    def update_preview(self):
        if self.data is None:
            return
        preview = self.data.head(100)
        self.preview_table.setRowCount(len(preview))
        self.preview_table.setColumnCount(len(preview.columns))
        self.preview_table.setHorizontalHeaderLabels([str(c) for c in preview.columns])
        for i in range(len(preview)):
            for j, col in enumerate(preview.columns):
                self.preview_table.setItem(
                    i, j, QTableWidgetItem(str(preview.iloc[i, j]))
                )

    def update_roles(self):
        if self.info is None:
            return
        self.roles_table.setRowCount(len(self.info.columns))
        for i, ci in enumerate(self.info.columns):
            self.roles_table.setItem(i, 0, QTableWidgetItem(ci.name))
            self.roles_table.setItem(i, 2, QTableWidgetItem(ci.dtype))
            combo = QComboBox()
            combo.addItems(["input", "target", "weight", "unused"])
            combo.setCurrentText(ci.role)
            self.roles_table.setCellWidget(i, 1, combo)

        self.stratify_combo.clear()
        self.stratify_combo.addItem("Нет", None)
        if self.data is not None:
            for col in self.data.columns:
                if str(self.data[col].dtype) in ("object", "category", "bool"):
                    self.stratify_combo.addItem(str(col), col)

    def get_target_columns(self) -> List[str]:
        targets: List[str] = []
        if self.info is None:
            return targets
        for i in range(self.roles_table.rowCount()):
            combo = self.roles_table.cellWidget(i, 1)
            if combo and combo.currentText() == "target":
                targets.append(self.roles_table.item(i, 0).text())
        return targets

    def get_split_data(self):
        targets = self.get_target_columns()
        if self.data is None or not targets:
            return None
        return split_data(
            self.data, targets,
            test_size=self.test_split.value(),
            val_size=self.val_split.value(),
            stratify=self.stratify_combo.currentData(),
        )


class NetworkArchitectureWidget(QWidget):
    """Вкладка «Сеть»: визуальный редактор архитектуры."""

    architectureChanged = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.architecture: Optional[NetworkArchitecture] = None
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)

        toolbar = QToolBar()
        act_add = QAction("Добавить слой", self)
        act_add.triggered.connect(self.add_layer)
        act_del = QAction("Удалить слой", self)
        act_del.triggered.connect(self.remove_layer)
        toolbar.addAction(act_add)
        toolbar.addAction(act_del)
        layout.addWidget(toolbar)

        self.layer_table = QTableWidget()
        self.layer_table.setColumnCount(7)
        self.layer_table.setHorizontalHeaderLabels([
            "Имя", "Тип", "Входы", "Выходы", "Активация", "Dropout", "BatchNorm",
        ])
        self.layer_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.layer_table)

        group = QGroupBox("Общие настройки")
        form = QFormLayout(group)
        self.scaling_combo = QComboBox()
        self.scaling_combo.addItems(["Среднее/Отклонение", "Мин/Макс", "Нет"])
        form.addRow("Масштабирование входов:", self.scaling_combo)
        self.probabilistic_check = QCheckBox("Вероятностный выход (классификация)")
        form.addRow(self.probabilistic_check)
        layout.addWidget(group)

    def set_architecture(self, arch: NetworkArchitecture):
        self.architecture = arch
        self.refresh_table()

    def refresh_table(self):
        if self.architecture is None:
            return
        self.layer_table.blockSignals(True)
        self.layer_table.setRowCount(len(self.architecture.layers))
        for row, layer in enumerate(self.architecture.layers):
            self.layer_table.setItem(row, 0, QTableWidgetItem(layer.name))
            self.layer_table.setItem(row, 1, QTableWidgetItem(layer.type))
            self.layer_table.setItem(row, 2, QTableWidgetItem(str(layer.input_size)))
            self.layer_table.setItem(row, 3, QTableWidgetItem(str(layer.output_size)))

            act = QComboBox()
            act.addItems([a.value for a in ActivationFunction])
            act.setCurrentText(layer.activation.value)
            self.layer_table.setCellWidget(row, 4, act)

            drop = QDoubleSpinBox()
            drop.setRange(0, 1)
            drop.setSingleStep(0.1)
            drop.setValue(layer.dropout)
            self.layer_table.setCellWidget(row, 5, drop)

            bn = QCheckBox()
            bn.setChecked(layer.batch_norm)
            self.layer_table.setCellWidget(row, 6, bn)
        self.layer_table.blockSignals(False)

        if self.architecture.scaling:
            methods = ["mean_std", "min_max", "none"]
            idx = methods.index(self.architecture.scaling.method)
            self.scaling_combo.setCurrentIndex(idx)
        self.probabilistic_check.setChecked(self.architecture.probabilistic_output)

    def add_layer(self):
        if self.architecture is None:
            self.architecture = NetworkArchitecture()
        self.architecture.layers.append(
            LayerConfig(
                name=f"layer_{len(self.architecture.layers) + 1}",
                type="perceptron",
                input_size=10,
                output_size=10,
            )
        )
        self.refresh_table()
        self.architectureChanged.emit(self.architecture)

    def remove_layer(self):
        row = self.layer_table.currentRow()
        if self.architecture and 0 <= row < len(self.architecture.layers):
            self.architecture.layers.pop(row)
            self.refresh_table()
            self.architectureChanged.emit(self.architecture)

    def get_architecture(self) -> Optional[NetworkArchitecture]:
        if self.architecture is None:
            return None
        for row in range(self.layer_table.rowCount()):
            layer = self.architecture.layers[row]
            act = self.layer_table.cellWidget(row, 4)
            if act:
                layer.activation = ActivationFunction(act.currentText())
            drop = self.layer_table.cellWidget(row, 5)
            if drop:
                layer.dropout = float(drop.value())
            bn = self.layer_table.cellWidget(row, 6)
            if bn:
                layer.batch_norm = bool(bn.isChecked())
        self.architecture.scaling.method = ["mean_std", "min_max", "none"][
            self.scaling_combo.currentIndex()
        ]
        self.architecture.probabilistic_output = self.probabilistic_check.isChecked()
        return self.architecture


class TrainingWidget(QWidget):
    """Вкладка «Обучение»."""

    trainingFinished = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.engine: Optional[NeuralEngine] = None
        self.train_loader = None
        self.val_loader = None
        self.thread: Optional[TrainingThread] = None
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)

        group = QGroupBox("Параметры обучения")
        form = QFormLayout(group)
        self.loss_combo = QComboBox()
        self.loss_combo.addItems([l.value for l in LossFunction])
        form.addRow("Функция потерь:", self.loss_combo)

        self.algorithm_combo = QComboBox()
        self.algorithm_combo.addItems([a.value for a in TrainingAlgorithm])
        form.addRow("Алгоритм:", self.algorithm_combo)

        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setRange(1e-6, 1)
        self.lr_spin.setDecimals(6)
        self.lr_spin.setSingleStep(0.001)
        self.lr_spin.setValue(0.001)
        form.addRow("Скорость обучения:", self.lr_spin)

        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 10000)
        self.epochs_spin.setValue(100)
        form.addRow("Эпох:", self.epochs_spin)

        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 10000)
        self.batch_spin.setValue(32)
        form.addRow("Размер пакета:", self.batch_spin)

        self.early_spin = QSpinBox()
        self.early_spin.setRange(0, 1000)
        self.early_spin.setValue(20)
        form.addRow("Ранняя остановка:", self.early_spin)
        layout.addWidget(group)

        progress_group = QGroupBox("Ход обучения")
        pv = QVBoxLayout(progress_group)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        pv.addWidget(self.progress_bar)
        self.status_label = QLabel("Готово")
        pv.addWidget(self.status_label)
        self.log_edit = QTextEdit()
        self.log_edit.setReadOnly(True)
        self.log_edit.setMaximumHeight(150)
        pv.addWidget(self.log_edit)
        layout.addWidget(progress_group)

        row = QHBoxLayout()
        self.btn_start = QPushButton("Начать обучение")
        self.btn_start.clicked.connect(self.start_training)
        self.btn_stop = QPushButton("Остановить")
        self.btn_stop.setEnabled(False)
        row.addWidget(self.btn_start)
        row.addWidget(self.btn_stop)
        layout.addLayout(row)

    def set_engine(self, engine: NeuralEngine):
        self.engine = engine

    def set_data_loaders(self, train_loader, val_loader):
        self.train_loader = train_loader
        self.val_loader = val_loader

    def start_training(self):
        if self.engine is None or self.train_loader is None:
            QMessageBox.warning(
                self, "Внимание",
                "Сначала настройте сеть и загрузите данные",
            )
            return
        self.engine.configure_training(
            loss=LossFunction(self.loss_combo.currentText()),
            algorithm=TrainingAlgorithm(self.algorithm_combo.currentText()),
            learning_rate=float(self.lr_spin.value()),
        )
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress_bar.setMaximum(self.epochs_spin.value())
        self.progress_bar.setValue(0)
        self.log_edit.clear()

        self.thread = TrainingThread(
            self.engine, self.train_loader, self.val_loader,
            self.epochs_spin.value(), self.early_spin.value(),
        )
        self.thread.finished_signal.connect(self._on_finished)
        self.thread.error_signal.connect(self._on_error)
        self.thread.start()

    def _on_finished(self, history: dict):
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.status_label.setText("Обучение завершено")
        self.trainingFinished.emit(history)

    def _on_error(self, msg: str):
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        QMessageBox.critical(self, "Ошибка обучения", msg)


class ResultsWidget(QWidget):
    """Вкладка «Результаты»."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        self.curves = QChartView()
        self.curves.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.tabs.addTab(self.curves, "Кривые обучения")
        self.summary = QTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setFont(QFont("Monospace", 10))
        self.tabs.addTab(self.summary, "Сводка модели")
        layout.addWidget(self.tabs)

    def set_history(self, history: dict):
        chart = QChart()
        chart.setTitle("История обучения")
        if history.get("train_loss"):
            s = QLineSeries()
            s.setName("Потеря (обучение)")
            for i, v in enumerate(history["train_loss"]):
                s.append(i + 1, v)
            chart.addSeries(s)
        if history.get("val_loss"):
            s = QLineSeries()
            s.setName("Потеря (валидация)")
            for i, v in enumerate(history["val_loss"]):
                s.append(i + 1, v)
            chart.addSeries(s)

        ax = QValueAxis()
        ax.setTitleText("Эпоха")
        chart.addAxis(ax, Qt.AlignmentFlag.AlignBottom)
        ay = QValueAxis()
        ay.setTitleText("Потеря")
        chart.addAxis(ay, Qt.AlignmentFlag.AlignLeft)
        for s in chart.series():
            s.attachAxis(ax)
            s.attachAxis(ay)
        chart.legend().setVisible(True)
        chart.legend().setAlignment(Qt.AlignmentFlag.AlignBottom)
        self.curves.setChart(chart)

    def set_model_summary(self, engine: NeuralEngine):
        if engine is None or engine.model is None:
            self.summary.setText("Модель не загружена")
            return
        lines = ["=== Сводка модели ===", f"Устройство: {engine.device}", ""]
        total = 0
        trainable = 0
        for name, p in engine.model.named_parameters():
            n = p.numel()
            total += n
            if p.requires_grad:
                trainable += n
            lines.append(f"{name:50s} {n:>10,}")
        lines += ["", f"Всего параметров: {total:,}",
                  f"Обучаемых: {trainable:,}"]
        self.summary.setText("\n".join(lines))


class MainWindow(QMainWindow):
    """Главное окно — аналог neuraleditor.exe."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Aimedica ANN — Редактор")
        self.resize(1400, 900)

        self.engine: Optional[NeuralEngine] = None
        self.current_data = None
        self.project_manager = ProjectManager()

        self.init_ui()
        self.create_actions()
        self.create_menus()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        left_splitter = QSplitter(Qt.Orientation.Vertical)
        self.project_tree = QTreeWidget()
        self.project_tree.setHeaderLabel("Проект")
        left_splitter.addWidget(self.project_tree)

        self.tabs = QTabWidget()
        self.data_widget = DataImportWidget()
        self.data_widget.dataLoaded.connect(self.on_data_loaded)
        self.tabs.addTab(self.data_widget, "Данные")

        self.network_widget = NetworkArchitectureWidget()
        self.tabs.addTab(self.network_widget, "Сеть")

        self.training_widget = TrainingWidget()
        self.training_widget.trainingFinished.connect(self.on_training_finished)
        self.tabs.addTab(self.training_widget, "Обучение")
        left_splitter.addWidget(self.tabs)
        left_splitter.setSizes([200, 500])

        self.results_widget = ResultsWidget()
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_splitter)
        splitter.addWidget(self.results_widget)
        splitter.setSizes([600, 800])
        main_layout.addWidget(splitter)

        self.statusBar().showMessage("Готово")

    def create_actions(self):
        self.act_new = QAction("Новый проект", self)
        self.act_new.setShortcut(QKeySequence.StandardKey.New)
        self.act_new.triggered.connect(self.new_project)

        self.act_open = QAction("Открыть проект", self)
        self.act_open.setShortcut(QKeySequence.StandardKey.Open)
        self.act_open.triggered.connect(self.open_project)

        self.act_save = QAction("Сохранить проект", self)
        self.act_save.setShortcut(QKeySequence.StandardKey.Save)
        self.act_save.triggered.connect(self.save_project)

        self.act_save_as = QAction("Сохранить как...", self)
        self.act_save_as.setShortcut(QKeySequence.StandardKey.SaveAs)
        self.act_save_as.triggered.connect(self.save_project_as)

        self.act_exit = QAction("Выход", self)
        self.act_exit.setShortcut(QKeySequence.StandardKey.Quit)
        self.act_exit.triggered.connect(self.close)

        self.act_train = QAction("Запустить обучение", self)
        self.act_train.setShortcut("F5")
        self.act_train.triggered.connect(self.run_training)

    def create_menus(self):
        menubar = self.menuBar()
        file_menu = menubar.addMenu("Файл")
        file_menu.addAction(self.act_new)
        file_menu.addAction(self.act_open)
        file_menu.addAction(self.act_save)
        file_menu.addAction(self.act_save_as)
        file_menu.addSeparator()
        file_menu.addAction(self.act_exit)

        train_menu = menubar.addMenu("Обучение")
        train_menu.addAction(self.act_train)

        toolbar = self.addToolBar("Основная панель")
        toolbar.addAction(self.act_new)
        toolbar.addAction(self.act_open)
        toolbar.addAction(self.act_save)
        toolbar.addSeparator()
        toolbar.addAction(self.act_train)

    def new_project(self):
        arch = create_mlp_architecture(input_size=10, hidden_sizes=[16, 8], output_size=1)
        self.network_widget.set_architecture(arch)
        self.project_manager = ProjectManager()
        self.current_data = None
        self.update_project_tree()
        self.statusBar().showMessage("Создан новый проект")

    def open_project(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть проект", "", "Проекты Aimedica ANN (*.ndproj)"
        )
        if not path:
            return
        try:
            project = self.project_manager.load(path)
            arch = NetworkArchitecture.from_dict(project.architecture)
            self.network_widget.set_architecture(arch)
            tc = project.training_config
            self.training_widget.loss_combo.setCurrentText(tc.get("loss", "mse"))
            self.training_widget.algorithm_combo.setCurrentText(tc.get("algorithm", "adam"))
            self.training_widget.lr_spin.setValue(float(tc.get("learning_rate", 0.001)))
            if self.project_manager.data is not None:
                self.current_data = self.project_manager.data
            self.update_project_tree()
            self.statusBar().showMessage(f"Открыт: {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка", f"Не удалось открыть проект: {exc}")

    def save_project(self):
        if self.project_manager.project_path:
            self.update_project_from_ui()
            self.project_manager.save(self.project_manager.project_path, engine=self.engine)
            self.statusBar().showMessage("Проект сохранён")
        else:
            self.save_project_as()

    def save_project_as(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить проект как", "", "Проекты Aimedica ANN (*.ndproj)"
        )
        if not path:
            return
        self.update_project_from_ui()
        self.project_manager.save(path, engine=self.engine)
        self.statusBar().showMessage(f"Сохранено: {path}")

    def update_project_from_ui(self):
        if self.project_manager.project is None:
            return
        arch = self.network_widget.get_architecture()
        if arch:
            self.project_manager.project.architecture = arch.to_dict()
        self.project_manager.project.training_config = {
            "loss": self.training_widget.loss_combo.currentText(),
            "algorithm": self.training_widget.algorithm_combo.currentText(),
            "learning_rate": float(self.training_widget.lr_spin.value()),
        }
        if self.current_data is not None:
            self.project_manager.data = self.current_data

    def update_project_tree(self):
        self.project_tree.clear()
        if self.project_manager.project is None:
            return
        proj = self.project_manager.project
        root = QTreeWidgetItem([proj.metadata.name])
        meta = QTreeWidgetItem(["Метаданные"])
        for k, v in proj.metadata.to_dict().items():
            meta.addChild(QTreeWidgetItem([f"{k}: {v}"]))
        root.addChild(meta)
        arch_item = QTreeWidgetItem(["Архитектура сети"])
        for layer in proj.architecture.get("layers", []):
            arch_item.addChild(QTreeWidgetItem([
                f"{layer['name']} ({layer['type']}) — "
                f"{layer['input_size']} → {layer['output_size']}"
            ]))
        root.addChild(arch_item)
        if self.current_data is not None:
            data_item = QTreeWidgetItem([
                f"Данные: {self.current_data.shape[0]} строк × "
                f"{self.current_data.shape[1]} столбцов"
            ])
            root.addChild(data_item)
        self.project_tree.addTopLevelItem(root)
        self.project_tree.expandAll()

    def on_data_loaded(self, df, info):
        self.current_data = df
        self.update_project_tree()
        self.statusBar().showMessage(
            f"Данные загружены: {df.shape[0]} строк, {df.shape[1]} столбцов"
        )

    def run_training(self):
        if self.current_data is None:
            QMessageBox.warning(self, "Внимание", "Сначала загрузите данные")
            return
        arch = self.network_widget.get_architecture()
        if arch is None:
            QMessageBox.warning(self, "Внимание", "Сначала задайте архитектуру")
            return
        splits = self.data_widget.get_split_data()
        if not splits:
            QMessageBox.warning(
                self, "Внимание", "Укажите целевые столбцы на вкладке «Данные»"
            )
            return

        import torch
        from torch.utils.data import TensorDataset, DataLoader

        self.engine = NeuralEngine(arch, device="auto")

        def loader(part, shuffle):
            X, y = splits[part]
            return DataLoader(
                TensorDataset(
                    torch.tensor(X, dtype=torch.float32),
                    torch.tensor(y, dtype=torch.float32),
                ),
                batch_size=self.training_widget.batch_spin.value(),
                shuffle=shuffle,
            )

        self.training_widget.set_engine(self.engine)
        self.training_widget.set_data_loaders(
            loader("train", True), loader("val", False)
        )
        self.training_widget.start_training()
        self.tabs.setCurrentWidget(self.training_widget)

    def on_training_finished(self, history: dict):
        self.results_widget.set_history(history)
        self.results_widget.set_model_summary(self.engine)
        self.results_widget.tabs.setCurrentIndex(0)
        if self.project_manager.project:
            self.project_manager.project.history = history
            pm = self.project_manager.project
            if self.engine and self.engine.model:
                pm.scaling_params = (
                    self.engine.model.scaling_params.to_dict()
                    if self.engine.model.scaling_params else None
                )
                pm.bounding_params = (
                    self.engine.model.bounding_params.to_dict()
                    if self.engine.model.bounding_params else None
                )
        self.statusBar().showMessage("Обучение завершено")


def main() -> int:
    if QT_BINDING is None:
        print("Графический интерфейс требует PySide6 или PyQt6.")
        print("Установите: pip install PySide6")
        return 1
    app = QApplication(sys.argv)
    app.setApplicationName("Aimedica ANN")
    app.setOrganizationName("Aimedica")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
