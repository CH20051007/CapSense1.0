import sys
import os
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QPushButton, QFileDialog, QGroupBox, QLabel, QTextEdit,
                             QProgressBar, QFrame, QComboBox, QMessageBox, QTabWidget,
                             QStatusBar, QGridLayout)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QIcon
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


# -------------------------- 基础工具函数 --------------------------
def get_resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


def get_capsense_dir():
    capsense_dir = os.path.join(os.path.abspath("."), "data")
    os.makedirs(capsense_dir, exist_ok=True)
    return capsense_dir


# -------------------------- 双模型定义 --------------------------
class ConAE(nn.Module):

    def __init__(self):
        super(ConAE, self).__init__()
        self.encoder1 = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=6, kernel_size=100, stride=10, padding=0, bias=False),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4, stride=4),
            nn.BatchNorm1d(6),
            nn.Dropout(0.1),
            nn.Conv1d(6, 10, kernel_size=5, stride=2, padding=0),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4, stride=4),
            nn.BatchNorm1d(10),
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(80, 10),
            nn.ReLU(),
            nn.Linear(10, 1)
        )

    def forward(self, x):
        encoder_out = self.encoder1(x)
        return self.regressor(encoder_out)
class CDC_CNN(nn.Module):
    """1D CNN结构，用于仿真数据的电容参数预测"""

    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv1d(1, 30, 10, stride=2, padding=5),
            nn.ReLU(),
            nn.MaxPool1d(6, 2),
            nn.Conv1d(30, 50, 9, padding=4),
            nn.ReLU(),
            nn.MaxPool1d(2, 2),
            nn.Conv1d(50, 70, 5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2, 2),
            nn.Dropout(0.1),
            nn.Flatten(),
            nn.Linear(6510, 60),
            nn.Linear(60, 1)
        )

    def forward(self, x):
        return self.model(x)


# -------------------------- 训练线程（双模型适配） --------------------------
class TrainWorker(QThread):
    train_progress = pyqtSignal(int)
    train_finished = pyqtSignal(str)
    train_error = pyqtSignal(str)

    def __init__(self, param_index, data_type, condition):
        super().__init__()
        self.param_index = param_index  # 0:C, 1:ESR
        self.param_name = ["C", "ESR"][param_index]
        self.data_type = data_type
        self.condition = condition
        self.save_dir = get_capsense_dir()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if self.data_type == "实验数据":
            self.waveform_len = 2801
            self.epoch_total = 16000
        else:
            self.waveform_len = 1500
            self.epoch_total = 200

    def get_file_path(self):
        file_map = {
            ("实验数据", "工况1"): get_resource_path(r"experiment.csv"),
            ("实验数据", "工况2"): get_resource_path("trainingdown123.csv"),
            ("仿真数据", "工况1"): get_resource_path(r"trainingup.csv"),
            ("仿真数据", "工况2"): get_resource_path(r"trainingdown.csv"),
        }
        return file_map.get((self.data_type, self.condition), file_map[("实验数据", "工况1")])

    def run(self):
        try:
            file_path = self.get_file_path()
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"数据文件不存在: {file_path}")
            load_data = np.loadtxt(file_path, delimiter=',')
            load_data = load_data[:, 0:600]

            x_raw = load_data[2:2 + self.waveform_len, :].T
            y_raw = load_data[self.param_index, :].T

            x_davg = np.zeros_like(x_raw)
            for i in range(x_raw.shape[0]):
                x_davg[i, :] = x_raw[i, :] - np.mean(x_raw[i, :])
            x_min = np.min(x_davg)
            x_max = np.max(x_davg)
            x_processed = (x_davg - x_min) / (x_max - x_min)

            if self.data_type == "实验数据":
                y_avg = np.average(y_raw)
                y_davg = y_raw - y_avg
                y_min = np.min(y_davg)
                y_max = np.max(y_davg)
                y_processed = (y_davg - y_min) / (y_max - y_min)
            else:
                y_avg = 0
                y_min = np.min(y_raw)
                y_max = np.max(y_raw)
                y_processed = (y_raw - y_min) / (y_max - y_min)

            x_train, x_test, y_train, y_test = train_test_split(
                x_processed, y_processed, test_size=0.25, shuffle=True
            )

            train_input = torch.tensor(x_train, dtype=torch.float32).unsqueeze(1).to(self.device)
            train_target = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(self.device)
            test_input = torch.tensor(x_test, dtype=torch.float32).unsqueeze(1).to(self.device)
            test_target = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(self.device)

            if self.data_type == "实验数据":
                model = ConAE().to(self.device)
            else:
                model = CDC_CNN().to(self.device)

            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=1e-3,
                weight_decay=1e-4 if self.data_type == "实验数据" else 0
            )

            best_test_score = 0.0
            for epoch in range(self.epoch_total):
                model.train()
                train_output = model(train_input)
                train_loss = criterion(train_output, train_target)

                optimizer.zero_grad()
                train_loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5000)
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    train_pred = train_output.cpu().numpy().squeeze()
                    train_score = r2_score(y_train, train_pred)
                    test_output = model(test_input)
                    test_pred = test_output.cpu().numpy().squeeze()
                    test_score = r2_score(y_test, test_pred)

                if self.data_type == "实验数据":
                    stop_condition = (train_score > 0.75) and (test_score > 0.95)
                else:
                    stop_condition = (train_score > 0.98) and (test_score > 0.98)
                if stop_condition:
                    break

                progress = int(((epoch + 1) / self.epoch_total) * 100)
                if (epoch + 1) % (self.epoch_total // 10) == 0:
                    self.train_progress.emit(progress)

            model_filename = f"{self.data_type}_{self.condition}_{self.param_name}_model.pth"
            model_path = os.path.join(self.save_dir, model_filename)
            torch.save(model.state_dict(), model_path)

            params = [y_avg, y_min, y_max] if self.data_type == "实验数据" else [y_min, y_max]
            params_filename = f"{self.data_type}_{self.condition}_{self.param_name}_params.npy"
            params_path = os.path.join(self.save_dir, params_filename)
            np.save(params_path, params)

            input_min_filename = f"{self.data_type}_{self.condition}_global_input_min.npy"
            input_max_filename = f"{self.data_type}_{self.condition}_global_input_max.npy"
            np.save(os.path.join(self.save_dir, input_min_filename), x_min)
            np.save(os.path.join(self.save_dir, input_max_filename), x_max)

            final_log = [
                f"===== {self.data_type} {self.condition} {self.param_name}模型训练完成 =====",
                f"最终训练得分：{train_score:.6f}",
                f"最终测试得分：{test_score:.6f}",
            ]
            for log in final_log:
                self.train_finished.emit(log)
            self.train_progress.emit(100)

        except Exception as e:
            self.train_error.emit(f"训练错误: {str(e)}")


# -------------------------- 推理线程 --------------------------
class InferenceWorker(QThread):
    progress = pyqtSignal(int)
    finished = pyqtSignal(float, float)
    error = pyqtSignal(str)

    def __init__(self, waveform, data_type, condition):
        super().__init__()
        self.waveform = waveform
        self.data_type = data_type
        self.condition = condition
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_dir = get_capsense_dir()

        if self.data_type == "实验数据":
            self.waveform_len = 2801
        else:
            self.waveform_len = 1500

        self.input_min = None
        self.input_max = None
        self.params = {'C': None, 'ESR': None}
        self.models = {'C': None, 'ESR': None}
        self.init_error = None

        self._load_models_and_params()

    def _load_models_and_params(self):
        try:
            input_min_path = os.path.join(
                self.model_dir, f"{self.data_type}_{self.condition}_global_input_min.npy"
            )
            input_max_path = os.path.join(
                self.model_dir, f"{self.data_type}_{self.condition}_global_input_max.npy"
            )
            if not (os.path.exists(input_min_path) and os.path.exists(input_max_path)):
                raise FileNotFoundError("全局输入归一化参数文件缺失")
            self.input_min = np.load(input_min_path)
            self.input_max = np.load(input_max_path)

            for param_name in ['C', 'ESR']:
                model_path = os.path.join(
                    self.model_dir, f"{self.data_type}_{self.condition}_{param_name}_model.pth"
                )
                if not os.path.exists(model_path):
                    raise FileNotFoundError(f"{param_name}模型文件缺失：{model_path}")

                if self.data_type == "实验数据":
                    self.models[param_name] = ConAE().to(self.device)
                else:
                    self.models[param_name] = CDC_CNN().to(self.device)
                self.models[param_name].load_state_dict(torch.load(model_path, map_location=self.device))
                self.models[param_name].eval()

                params_path = os.path.join(
                    self.model_dir, f"{self.data_type}_{self.condition}_{param_name}_params.npy"
                )
                if not os.path.exists(params_path):
                    raise FileNotFoundError(f"{param_name}标签参数文件缺失：{params_path}")
                self.params[param_name] = np.load(params_path)

        except Exception as e:
            self.init_error = f"初始化错误: {str(e)}"
            self.error.emit(self.init_error)

    def preprocess_input(self, data):
        if self.input_min is None or self.input_max is None:
            raise RuntimeError("输入归一化参数未加载")

        if len(data) >= self.waveform_len:
            data = data[:self.waveform_len]
        else:
            data = np.pad(data, (0, self.waveform_len - len(data)))

        centered_data = data - np.mean(data)
        normalized_data = (centered_data - self.input_min) / (self.input_max - self.input_min + 1e-8)

        return torch.tensor(normalized_data, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(self.device)

    def run(self):
        try:
            if self.init_error:
                raise RuntimeError(self.init_error)

            tensor_data = self.preprocess_input(self.waveform)
            self.progress.emit(30)

            with torch.no_grad():
                c_pred = self.models['C'](tensor_data).item()
                self.progress.emit(60)
                esr_pred = self.models['ESR'](tensor_data).item()
                self.progress.emit(90)

            if self.data_type == "实验数据":
                c_avg, c_min, c_max = self.params['C']
                esr_avg, esr_min, esr_max = self.params['ESR']
                c_value = c_pred * (c_max - c_min) + c_min + c_avg
                esr_value = esr_pred * (esr_max - esr_min) + esr_min + esr_avg
            else:
                c_min, c_max = self.params['C']
                esr_min, esr_max = self.params['ESR']
                c_value = c_pred * (c_max - c_min) + c_min
                esr_value = esr_pred * (esr_max - esr_min) + esr_min

            self.progress.emit(100)
            self.finished.emit(c_value, esr_value)

        except Exception as e:
            self.error.emit(f"推理错误: {str(e)}")


# -------------------------- UI界面 --------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.current_waveform = None
        self.current_data_type = "实验数据"
        self.current_condition = "工况1"
        self.waveform_len = 2801

        self.init_ui()
        self._update_ui_after_condition_change()

        self.train_thread = None
        self.inference_thread = None

    def init_ui(self):
        self.setWindowTitle("CapSense电容参数智能辨识系统")
        self.setGeometry(100, 100, 1100, 700)

        try:
            icon_path = get_resource_path("icon.png")
            if os.path.exists(icon_path):
                self.setWindowIcon(QIcon(icon_path))
        except:
            pass

        # 全局样式表（移除按钮hover冲突配置）
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f0f5ff;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
            QPushButton:disabled {
                /* 禁用状态不强制灰色，保持原样式基础上降低透明度 */
                opacity: 0.7;
            }
            QTextEdit, QComboBox, QLabel {
                background-color: #ffffff;
                border: 1px solid #c0c0c0;
                border-radius: 4px;
                padding: 5px;
            }
            QProgressBar {
                border: 1px solid #c0c0c0;
                border-radius: 4px;
                text-align: center;
                background-color: #ffffff;
            }
            QProgressBar::chunk {
                background-color: #4a86e8;
                width: 10px;
            }
            QLabel#title {
                font-size: 18pt;
                font-weight: bold;
                color: #1a4480;
                padding: 10px;
            }
            QLabel#value {
                font-size: 20pt;
                font-weight: bold;
                color: #1a4480;
                padding: 10px;
                border: 2px solid #4a86e8;
                border-radius: 8px;
                background-color: #e6f0ff;
            }
        """)

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout(main_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(15)

        title_label = QLabel("CapSense电容参数智能辨识系统")
        title_label.setObjectName("title")
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("""
            background-color: #4a86e8;
            color: white;
            border-radius: 8px;
            padding: 15px;
            font-size: 22pt;
            font-weight: bold;
        """)
        main_layout.addWidget(title_label)

        content_widget = QWidget()
        content_layout = QHBoxLayout(content_widget)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(15)

        # 左侧控制面板
        left_panel = QFrame()
        left_panel.setFrameShape(QFrame.StyledPanel)
        left_panel.setStyleSheet("""
            background-color: #ffffff;
            border-radius: 8px;
            border: 1px solid #c0c0c0;
            padding: 10px;
        """)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(15)

        # 数据类型选择
        data_type_group = QGroupBox("当前数据类型")
        data_type_layout = QVBoxLayout(data_type_group)
        data_type_layout.setSpacing(10)
        self.data_type_combo = QComboBox()
        self.data_type_combo.addItems(["实验数据", "仿真数据"])
        self.data_type_combo.setCurrentIndex(0)
        self.data_type_combo.currentTextChanged.connect(self.on_data_type_changed)
        data_type_layout.addWidget(self.data_type_combo)
        left_layout.addWidget(data_type_group)

        # 实验数据选择
        exp_data_group = QGroupBox("实验数据")
        exp_data_layout = QVBoxLayout(exp_data_group)
        exp_data_layout.setSpacing(10)
        exp_data_layout.addWidget(QLabel("选择工况:"))
        self.exp_condition_combo = QComboBox()
        self.exp_condition_combo.addItems(["工况1", "工况2"])
        self.exp_condition_combo.setCurrentIndex(0)
        self.exp_condition_combo.currentTextChanged.connect(self.on_exp_condition_changed)
        exp_data_layout.addWidget(self.exp_condition_combo)
        left_layout.addWidget(exp_data_group)

        # 仿真数据选择
        sim_data_group = QGroupBox("仿真数据")
        sim_data_layout = QVBoxLayout(sim_data_group)
        sim_data_layout.setSpacing(10)
        sim_data_layout.addWidget(QLabel("选择工况:"))
        self.sim_condition_combo = QComboBox()
        self.sim_condition_combo.addItems(["工况1", "工况2"])
        self.sim_condition_combo.setCurrentIndex(0)
        self.sim_condition_combo.currentTextChanged.connect(self.on_sim_condition_changed)
        sim_data_layout.addWidget(self.sim_condition_combo)
        left_layout.addWidget(sim_data_group)

        # 模型训练组件
        train_group = QGroupBox("模型训练")
        train_layout = QVBoxLayout(train_group)
        train_layout.setSpacing(10)

        # 训练电容模型按钮（带悬浮变白效果）
        self.btn_train_c = QPushButton("训练电容模型")
        self.btn_train_c.setStyleSheet("""
            QPushButton {  /* 正常状态 */
                background-color: #4a86e8;
                color: white;
                font-family: "Arial";
                font-size: 14px;
                border: 2px solid #2980b9;
                padding: 10px;
            }
            QPushButton:hover {  /* 鼠标悬浮 */
                background-color: #ffffff;
                color: #1a4480;
            }
            QPushButton:pressed {  /* 点击时 */
                background-color: #4a86e8;
                color: white;
            }
        """)
        self.btn_train_c.clicked.connect(lambda: self.start_training(0))

        # 训练电阻模型按钮（带悬浮变白效果）
        self.btn_train_esr = QPushButton("训练电阻模型")
        self.btn_train_esr.setStyleSheet("""
            QPushButton {  /* 正常状态 */
                background-color: #4a86e8;
                color: white;
                font-family: "Arial";
                font-size: 14px;
                border: 2px solid #2980b9;
                padding: 10px;
            }
            QPushButton:hover {  /* 鼠标悬浮 */
                background-color: #ffffff;
                color: #1a4480;
            }
            QPushButton:pressed {  /* 点击时 */
                background-color: #4a86e8;
                color: white;
            }
        """)
        self.btn_train_esr.clicked.connect(lambda: self.start_training(1))

        self.train_status = QTextEdit()
        self.train_status.setReadOnly(True)
        self.train_status.setMinimumHeight(200)
        self.train_status.setPlaceholderText("训练日志将显示在这里...")

        train_layout.addWidget(self.btn_train_c)
        train_layout.addWidget(self.btn_train_esr)
        train_layout.addWidget(QLabel("训练日志:"))
        train_layout.addWidget(self.train_status)
        left_layout.addWidget(train_group)

        left_layout.addStretch(1)
        content_layout.addWidget(left_panel, 1)

        # 右侧显示面板
        right_panel = QFrame()
        right_panel.setFrameShape(QFrame.StyledPanel)
        right_panel.setStyleSheet("""
            background-color: #ffffff;
            border-radius: 8px;
            border: 1px solid #c0c0c0;
            padding: 10px;
        """)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(15)

        # 波形显示标签页
        self.waveform_tab = QWidget()
        waveform_layout = QVBoxLayout(self.waveform_tab)
        waveform_layout.setSpacing(15)

        # 波形显示区域
        wave_group = QGroupBox("波形显示")
        wave_layout = QVBoxLayout(wave_group)

        self.figure = Figure(figsize=(8, 6))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.ax = self.figure.add_subplot(111)
        self.ax.grid(True, linestyle='--', alpha=0.6)
        wave_layout.addWidget(self.canvas)
        waveform_layout.addWidget(wave_group)

        # 使用区
        usage_group = QGroupBox("使用区")
        usage_layout = QVBoxLayout(usage_group)

        # 上传数据集按钮（带悬浮变白效果）
        usage_file_layout = QHBoxLayout()
        self.btn_load_usage_file = QPushButton("上传数据集")
        self.btn_load_usage_file.setStyleSheet("""
            QPushButton {  /* 正常状态 */
                background-color: #4a86e8;
                color: white;
                font-family: "Arial";
                font-size: 14px;
                border: 2px solid #2980b9;
                padding: 10px;
            }
            QPushButton:hover {  /* 鼠标悬浮 */
                background-color: #ffffff;
                color: #1a4480;
            }
            QPushButton:pressed {  /* 点击时 */
                background-color: #4a86e8;
                color: white;
            }
        """)
        try:
            upload_icon_path = get_resource_path("upload.png")
            if os.path.exists(upload_icon_path):
                self.btn_load_usage_file.setIcon(QIcon(upload_icon_path))
        except:
            pass

        self.btn_load_usage_file.clicked.connect(self.load_usage_file)
        usage_file_layout.addWidget(self.btn_load_usage_file)
        usage_layout.addLayout(usage_file_layout)

        # 进度条组件
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.progress.setFixedHeight(20)
        usage_layout.addWidget(self.progress)

        waveform_layout.addWidget(usage_group)

        # 结果显示组件
        result_group = QGroupBox("检测结果")
        result_layout = QGridLayout(result_group)
        result_layout.setHorizontalSpacing(20)
        result_layout.setVerticalSpacing(15)

        c_label = QLabel("电容值 (uF):")
        c_label.setStyleSheet("font-weight: bold;")
        self.c_value_label = QLabel("--.--")
        self.c_value_label.setObjectName("value")
        self.c_value_label.setAlignment(Qt.AlignCenter)

        esr_label = QLabel("等效电阻 (mΩ):")
        esr_label.setStyleSheet("font-weight: bold;")
        self.esr_value_label = QLabel("--.--")
        self.esr_value_label.setObjectName("value")
        self.esr_value_label.setAlignment(Qt.AlignCenter)

        result_layout.addWidget(c_label, 0, 0)
        result_layout.addWidget(self.c_value_label, 0, 1)
        result_layout.addWidget(esr_label, 1, 0)
        result_layout.addWidget(self.esr_value_label, 1, 1)

        waveform_layout.addWidget(result_group)

        right_layout.addWidget(self.waveform_tab)
        content_layout.addWidget(right_panel, 3)

        main_layout.addWidget(content_widget, 1)

        # 添加状态栏
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("就绪 | 系统初始化完成")

    # UI交互方法
    def on_exp_condition_changed(self, condition):
        if self.current_data_type == "实验数据":
            self.current_condition = condition
            self._update_ui_after_condition_change()

    def on_sim_condition_changed(self, condition):
        if self.current_data_type == "仿真数据":
            self.current_condition = condition
            self._update_ui_after_condition_change()

    def on_data_type_changed(self, data_type):
        self.current_data_type = data_type
        self.waveform_len = 2801 if data_type == "实验数据" else 1500
        if data_type == "实验数据":
            self.current_condition = self.exp_condition_combo.currentText()
        else:
            self.current_condition = self.sim_condition_combo.currentText()
        self._update_ui_after_condition_change()

    def _update_ui_after_condition_change(self):
        self.current_waveform = None
        self.ax.clear()
        self.ax.grid(True, linestyle='--', alpha=0.6)
        self.ax.set_title(
            f"{self.current_data_type} - {self.current_condition} 请上传数据集",
            fontsize=12, fontweight='bold'
        )
        self.ax.set_ylabel("电压 (V)", fontsize=10)
        self.canvas.draw()
        self.c_value_label.setText("--.--")
        self.esr_value_label.setText("--.--")
        self.status_bar.showMessage(f"就绪 | 当前：{self.current_data_type} - {self.current_condition}")

    def start_training(self, param_index):
        param_name = ["C", "ESR"][param_index]
        self.btn_train_c.setEnabled(False)
        self.btn_train_esr.setEnabled(False)
        init_log = f"------- 开始训练[{self.current_data_type} - {self.current_condition}]的{param_name}模型 -------"
        self.train_status.append(init_log)
        self.status_bar.showMessage(f"训练中 | [{self.current_data_type} - {self.current_condition}]的{param_name}模型")

        self.train_thread = TrainWorker(param_index, self.current_data_type, self.current_condition)
        self.train_thread.train_finished.connect(self.on_train_finished)
        self.train_thread.train_error.connect(self.show_error)
        self.train_thread.train_progress.connect(self.update_progress)
        self.train_thread.start()

    def on_train_finished(self, message):
        self.train_status.append(message)
        if "训练完成" in message:
            self.btn_train_c.setEnabled(True)
            self.btn_train_esr.setEnabled(True)
            self.status_bar.showMessage(f"就绪 | 训练完成：{self.current_data_type} - {self.current_condition}")

    def load_usage_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择CSV文件", "", "CSV文件 (*.csv)")
        if not file_path:
            return

        try:
            data = pd.read_csv(file_path).values
            if data.ndim == 1:
                data = data.reshape(-1, 1)

            if data.shape[0] > 2:
                waveform = data[:, 0]
                self.current_waveform = waveform
                self.update_waveform(waveform)
                self.start_inference(waveform)
                self.status_bar.showMessage(f"就绪 | 已加载：{os.path.basename(file_path)}")
            else:
                QMessageBox.warning(self, "数据格式错误", "CSV文件格式不正确，无法提取波形数据")
        except Exception as e:
            self.show_error(f"加载文件失败: {str(e)}")

    def update_waveform(self, data):
        self.ax.clear()
        self.ax.plot(data[:self.waveform_len], color='#1a4480', linewidth=1.5)
        self.ax.set_title(
            f"{self.current_data_type} - {self.current_condition} 已加载波形",
            fontsize=12, fontweight='bold'
        )
        self.ax.set_xlabel("采样点", fontsize=10)
        self.ax.set_ylabel("电压 (V)", fontsize=10)
        self.ax.grid(True, linestyle='--', alpha=0.6)
        self.canvas.draw()

    def start_inference(self, waveform):
        self.btn_load_usage_file.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setValue(0)
        self.status_bar.showMessage(f"分析中 | [{self.current_data_type} - {self.current_condition}]参数辨识")

        self.inference_thread = InferenceWorker(waveform, self.current_data_type, self.current_condition)
        self.inference_thread.progress.connect(self.update_progress)
        self.inference_thread.finished.connect(self.show_results)
        self.inference_thread.error.connect(self.show_error)
        self.inference_thread.start()

    def update_progress(self, value):
        self.progress.setValue(value)
        if value == 100:
            self.progress.setVisible(False)
            self.btn_load_usage_file.setEnabled(True)

    def show_results(self, c, esr):
        self.c_value_label.setText(f"{c:.4f}")
        self.esr_value_label.setText(f"{esr:.4f}")
        self.train_status.append(f"\n当前：{self.current_data_type} - {self.current_condition}")
        self.train_status.append(f"电容值: {c:.4f} uF")
        self.train_status.append(f"等效电阻: {esr:.4f} mΩ")
        self.status_bar.showMessage(f"就绪 | 分析完成：{self.current_data_type} - {self.current_condition}")

    def show_error(self, msg):
        QMessageBox.critical(self, "错误", msg)
        self.train_status.append(f"\n错误: {msg}")
        self.status_bar.showMessage(f"错误 | {msg[:20]}...")
        self.btn_load_usage_file.setEnabled(True)
        self.progress.setVisible(False)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    font = QFont("Microsoft YaHei", 9)
    app.setFont(font)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())