import sys, os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "lib"))
sys.path.append("/opt/piper/venv/lib/python3.12/site-packages")
import cv2

os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = (
    "/opt/piper/venv/lib/python3.12/site-packages/PyQt5/Qt5/plugins/platforms"
)
from PyQt5 import QtCore as C, QtWidgets as W, QtGui as G
