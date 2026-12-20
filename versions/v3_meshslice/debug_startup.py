# Copyright (c) 2026 Suhrid Ghosh
# Licensed under the MIT License. See LICENSE for details.
# SPDX-License-Identifier: MIT
"""
debug_startup.py — find out why master_gui.py does not open.

Run from anywhere:   python versions/v3_meshslice/debug_startup.py
Every stage of the GUI launch is written to debug_startup.log next to this file,
including hard crashes (faulthandler). Close the window (if one appears) after a few seconds.
"""
import sys, os, time, platform, traceback, faulthandler
HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "debug_startup.log")
f = open(LOG, "w", buffering=1)
faulthandler.enable(file=f, all_threads=True)

def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True); f.write(line + "\n"); f.flush()

def stage(name, fn):
    log(f"START {name}")
    try:
        r = fn(); log(f"OK    {name}"); return r
    except BaseException:
        log(f"FAIL  {name}\n{traceback.format_exc()}"); raise

log(f"python {sys.version}")
log(f"executable {sys.executable}")
log(f"platform {platform.platform()}  machine {platform.machine()}")
log(f"cwd {os.getcwd()}")
for k in ("QT_QPA_PLATFORM", "QT_PLUGIN_PATH", "DYLD_LIBRARY_PATH",
          "DYLD_FALLBACK_LIBRARY_PATH", "CONDA_DEFAULT_ENV", "PYTHONPATH"):
    log(f"env {k}={os.environ.get(k)}")
sys.path.insert(0, HERE)

try:
    PS = stage("import PySide6", lambda: __import__("PySide6"))
    log(f"PySide6 {PS.__version__} at {os.path.dirname(PS.__file__)}")
    from PySide6 import QtCore
    log(f"Qt runtime {QtCore.qVersion()}")
    stage("import QtWidgets", lambda: __import__("PySide6.QtWidgets"))
    for m in ("numpy", "tifffile", "trimesh", "pandas", "cv2"):
        mod = stage(f"import {m}", lambda m=m: __import__(m))
        log(f"   {m} {getattr(mod, '__version__', '?')}")
    for m in ("step1_combine_ply", "step2_voxelise", "step3_extract_tifs", "step4_measure"):
        stage(f"import {m}", lambda m=m: __import__(m))
    g = stage("import master_gui", lambda: __import__("master_gui"))
    log(f"open3d loaded at startup: {'open3d' in sys.modules}")

    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import QTimer
    app = stage("create QApplication", lambda: QApplication(sys.argv))
    log(f"Qt platform plugin: {app.platformName()}")
    scr = app.primaryScreen()
    log(f"primary screen: {scr.name() if scr else None} {scr.geometry() if scr else ''}")
    w = stage("create MainWindow", lambda: g.MainWindow())
    stage("show window", lambda: (w.show(), w.raise_(), w.activateWindow()))
    log(f"window visible={w.isVisible()} geometry={w.geometry()} title={w.windowTitle()!r}")
    QTimer.singleShot(1500, lambda: log(f"event loop alive; window visible={w.isVisible()} "
                                         f"geometry={w.geometry()}"))
    log("entering event loop (close the window to finish)")
    rc = app.exec()
    log(f"event loop ended, exit code {rc}")
except BaseException:
    log("STOPPED with the error above")
finally:
    log("debug_startup finished")
