"""
Просмотрщик моделей (аналог neuralviewer.exe).

Загрузка обученной модели .ndproj, ввод значений признаков,
предсказание и анализ чувствительности входов.
"""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

try:
    from PySide6.QtWidgets import (
        QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
        QGroupBox, QTextEdit, QScrollArea, QPushButton, QDoubleSpinBox,
        QApplication, QFileDialog, QMessageBox, QSplitter, QLabel,
    )
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QAction, QPainter
    from PySide6.QtCharts import QChart, QChartView, QBarSeries, QBarSet, QBarCategoryAxis, QValueAxis
    QT_BINDING = "PySide6"
except ImportError:
    try:
        from PyQt6.QtWidgets import (  # type: ignore
            QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
            QGroupBox, QTextEdit, QScrollArea, QPushButton, QDoubleSpinBox,
            QApplication, QFileDialog, QMessageBox, QSplitter, QLabel,
        )
        from PyQt6.QtCore import Qt  # type: ignore
        from PyQt6.QtGui import QAction, QPainter  # type: ignore
        from PyQt6.QtCharts import (  # type: ignore
            QChart, QChartView, QBarSeries, QBarSet, QBarCategoryAxis, QValueAxis,
        )
        QT_BINDING = "PyQt6"
    except ImportError:
        QT_BINDING = None

from ..core.engine import NeuralEngine, NetworkArchitecture
from ..data.project import ProjectManager


class NeuralViewer(QMainWindow):
    """Окно просмотра и интерактивного предсказания."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Aimedica ANN — Просмотрщик")
        self.resize(1200, 800)
        self.engine: Optional[NeuralEngine] = None
        self.input_widgets: Dict[str, QDoubleSpinBox] = {}
        self.init_ui()
        self.create_actions()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        left = QWidget()
        left.setMaximumWidth(360)
        lv = QVBoxLayout(left)

        info_group = QGroupBox("Сведения о модели")
        ig = QVBoxLayout(info_group)
        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setMaximumHeight(220)
        ig.addWidget(self.info_text)
        lv.addWidget(info_group)

        input_group = QGroupBox("Входные значения")
        il = QVBoxLayout(input_group)
        self.form = QFormLayout()
        container = QWidget()
        container.setLayout(self.form)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(container)
        il.addWidget(scroll)
        lv.addWidget(input_group)

        self.btn_predict = QPushButton("Предсказать")
        self.btn_predict.setEnabled(False)
        self.btn_predict.clicked.connect(self.run_prediction)
        lv.addWidget(self.btn_predict)
        lv.addStretch()

        right = QSplitter(Qt.Orientation.Vertical)
        self.output_chart = QChartView()
        self.output_chart.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.sensitivity_chart = QChartView()
        self.sensitivity_chart.setRenderHint(QPainter.RenderHint.Antialiasing)
        right.addWidget(self.output_chart)
        right.addWidget(self.sensitivity_chart)

        layout.addWidget(left)
        layout.addWidget(right, 1)

    def create_actions(self):
        act_open = QAction("Открыть модель", self)
        act_open.setShortcut("Ctrl+O")
        act_open.triggered.connect(self.open_model)
        act_exit = QAction("Выход", self)
        act_exit.setShortcut("Ctrl+Q")
        act_exit.triggered.connect(self.close)
        menu = self.menuBar().addMenu("Файл")
        menu.addAction(act_open)
        menu.addSeparator()
        menu.addAction(act_exit)

    def open_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть модель", "", "Модель Aimedica ANN (*.ndproj)"
        )
        if path:
            try:
                self.load_model(path)
            except Exception as exc:
                QMessageBox.critical(self, "Ошибка", f"Не удалось открыть модель: {exc}")

    def load_model(self, path: str):
        path = Path(path)
        project = ProjectManager().load(path)
        arch = NetworkArchitecture.from_dict(project.architecture)
        engine = NeuralEngine(arch, device="auto")
        import torch
        with zipfile.ZipFile(path, "r") as zf:
            if "weights.pt" in zf.namelist():
                engine.model.load_state_dict(
                    torch.load(io.BytesIO(zf.read("weights.pt")),
                               map_location=engine.device, weights_only=True)
                )
        self.engine = engine
        self.info_text.setText(self._format_info(project))
        self._create_inputs(arch)
        self.btn_predict.setEnabled(True)
        self.statusBar().showMessage(f"Загружено: {path}")

    @staticmethod
    def _format_info(project) -> str:
        lines = [
            f"Название: {project.metadata.name}",
            f"Версия: {project.metadata.version}",
            f"Тип задачи: {project.metadata.problem_type}",
            f"Слоёв: {len(project.architecture.get('layers', []))}",
            "",
        ]
        for i, layer in enumerate(project.architecture.get("layers", [])):
            lines.append(
                f"{i + 1}. {layer['name']} ({layer['type']}): "
                f"{layer['input_size']} → {layer['output_size']}, "
                f"активация={layer.get('activation', '-')}"
            )
        return "\n".join(lines)

    def _create_inputs(self, arch: NetworkArchitecture):
        for w in self.input_widgets.values():
            w.deleteLater()
        self.input_widgets.clear()
        while self.form.rowCount():
            self.form.removeRow(0)

        in_size = 0
        for layer in arch.layers:
            if layer.type == "scaling":
                in_size = layer.input_size
                break
        if in_size == 0 and arch.layers:
            in_size = arch.layers[0].input_size

        for i in range(in_size):
            spin = QDoubleSpinBox()
            spin.setRange(-1000, 1000)
            spin.setDecimals(4)
            spin.setSingleStep(0.1)
            self.input_widgets[f"input_{i}"] = spin
            self.form.addRow(f"Признак {i + 1}:", spin)

    def run_prediction(self):
        if self.engine is None:
            return
        values = [
            self.input_widgets[f"input_{i}"].value()
            for i in range(len(self.input_widgets))
        ]
        if not values:
            return
        X = np.array([values], dtype=np.float32)
        pred = self.engine.predict(X)
        self._show_output(pred)
        self._show_sensitivity(values, pred)

    def _show_output(self, pred: np.ndarray):
        y = pred.ravel()
        chart = QChart()
        chart.setTitle("Выход модели")
        series = QBarSeries()
        bar_set = QBarSet("Предсказание")
        for v in y:
            bar_set.append(float(v))
        series.append(bar_set)
        chart.addSeries(series)
        ax = QBarCategoryAxis()
        ax.append([f"Выход {i + 1}" for i in range(len(y))])
        chart.addAxis(ax, Qt.AlignmentFlag.AlignBottom)
        ay = QValueAxis()
        ay.setTitleText("Значение")
        chart.addAxis(ay, Qt.AlignmentFlag.AlignLeft)
        series.attachAxis(ax)
        series.attachAxis(ay)
        chart.legend().setVisible(True)
        self.output_chart.setChart(chart)

    def _show_sensitivity(self, values: List[float], base_pred: np.ndarray):
        eps = 1e-4
        base = base_pred.ravel()
        sens = []
        for i in range(len(values)):
            Xp = np.array([values], dtype=np.float32)
            Xp[0, i] += eps
            pp = self.engine.predict(Xp).ravel()
            sens.append(float(np.mean(np.abs(pp - base)) / eps))

        chart = QChart()
        chart.setTitle("Чувствительность ко входам (конечные разности)")
        series = QBarSeries()
        bar_set = QBarSet("Чувствительность")
        for v in sens:
            bar_set.append(v)
        series.append(bar_set)
        chart.addSeries(series)
        ax = QBarCategoryAxis()
        ax.append([f"Признак {i + 1}" for i in range(len(sens))])
        chart.addAxis(ax, Qt.AlignmentFlag.AlignBottom)
        ay = QValueAxis()
        ay.setTitleText("dВыход / dВход")
        chart.addAxis(ay, Qt.AlignmentFlag.AlignLeft)
        series.attachAxis(ax)
        series.attachAxis(ay)
        chart.legend().setVisible(True)
        self.sensitivity_chart.setChart(chart)


def main() -> int:
    if QT_BINDING is None:
        print("Просмотрщик требует PySide6 или PyQt6: pip install PySide6")
        return 1
    app = QApplication(sys.argv)
    app.setApplicationName("Aimedica ANN — Просмотрщик")
    w = NeuralViewer()
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
