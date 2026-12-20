# Copyright (c) 2026 Suhrid Ghosh
# Licensed under the MIT License. See LICENSE for details.
# SPDX-License-Identifier: MIT
"""
master_gui.py — PySide6 GUI for the Cell Microscopy Pipeline.

  Step 0 · Diagnose        — diagnose_pipeline.py
  Step 1 · Combine PLYs    — step1_combine_ply.py
  Step 2 · Voxelise Cells  — step2_voxelise.py
  Step 3 · Extract TIFs    — step3_extract_tifs.py
  Step 4 · Measure         — step4_measure.py

Usage:  python master_gui.py
"""
from __future__ import annotations
import sys, traceback
from pathlib import Path
from typing import Callable

from PySide6.QtCore    import Qt, QThread, Signal, Slot
from PySide6.QtGui     import QFont, QTextCursor
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QDoubleSpinBox, QFileDialog, QFrame,
    QGroupBox, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
    QProgressBar, QPushButton, QSplitter, QTabWidget,
    QTextEdit, QVBoxLayout, QWidget,
)

from step1_combine_ply  import combine_plys
from step2_voxelise     import voxelise_cells
from step3_extract_tifs import extract_and_save, get_channel_count
from step4_measure      import measure_cells
from scale_utils        import (detect_scale, describe as describe_scale,
                                DEFAULT_XY, DEFAULT_Z)


def run_diagnosis(*a, **k):
    # open3d is imported only when Step 0 is actually run, so a missing or broken
    # open3d (or an open3d/Qt clash on macOS) cannot stop the GUI from opening.
    try:
        from diagnose_pipeline import run_diagnosis as _rd
    except Exception as e:
        raise RuntimeError(f"Diagnosis unavailable (needs a working open3d): {e}")
    return _rd(*a, **k)


# ── reusable widgets ─────────────────────────────────────────────────────────

class BrowseRow(QWidget):
    def __init__(self, label, mode="folder", file_filter="", parent=None):
        super().__init__(parent)
        self._mode, self._filter = mode, file_filter
        row = QHBoxLayout(self)
        row.setContentsMargins(0,0,0,0); row.setSpacing(6)
        lbl = QLabel(label); lbl.setFixedWidth(170)
        self.edit = QLineEdit()
        self.edit.setPlaceholderText("Click Browse… or type a path")
        btn = QPushButton("Browse…"); btn.setFixedWidth(80)
        btn.clicked.connect(self._browse)
        row.addWidget(lbl); row.addWidget(self.edit, 1); row.addWidget(btn)

    def _browse(self):
        if self._mode == "folder":
            p = QFileDialog.getExistingDirectory(self, "Select folder")
        elif self._mode == "open_file":
            p, _ = QFileDialog.getOpenFileName(self, "Open file", filter=self._filter)
        else:
            p, _ = QFileDialog.getSaveFileName(self, "Save file as", filter=self._filter)
        if p: self.edit.setText(p)

    @property
    def path(self): return self.edit.text().strip()


class SpinRow(QWidget):
    def __init__(self, label, lo, hi, step, decimals, default, tip="", parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0,0,0,0); row.setSpacing(6)
        lbl = QLabel(label); lbl.setFixedWidth(170)
        self.spin = QDoubleSpinBox()
        self.spin.setRange(lo, hi); self.spin.setSingleStep(step)
        self.spin.setDecimals(decimals); self.spin.setValue(default)
        if tip: self.spin.setToolTip(tip)
        row.addWidget(lbl); row.addWidget(self.spin); row.addStretch()

    @property
    def value(self): return self.spin.value()


class ScaleBox(QGroupBox):
    """Voxel scale: auto-detect (TIFF calibration + LimeSegParams.xml) or manual."""
    def __init__(self, get_ply, get_tif, title="Physical Pixel / Voxel Size", parent=None):
        super().__init__(title, parent)
        self._get_ply, self._get_tif = get_ply, get_tif
        g = QVBoxLayout(self); g.setSpacing(8)
        self.auto_cb = QCheckBox(
            "Auto-detect from TIFF calibration + LimeSegParams.xml (recommended)")
        self.auto_cb.setChecked(True)
        self.xy_pixel = SpinRow("XY pixel size (um):", 0.0001, 10.0, 0.001, 5, DEFAULT_XY,
                                "Manual mode only. Physical XY pixel size in um.")
        self.z_step   = SpinRow("Z step size (um):", 0.0001, 100.0, 0.1, 5, DEFAULT_Z,
                                "Manual mode only. Physical Z step in um.\n"
                                "ZScale = z_step / xy_pixel.")
        row = QHBoxLayout(); row.setContentsMargins(0, 0, 0, 0)
        self.detect_btn = QPushButton("Detect now"); self.detect_btn.setFixedWidth(110)
        self.detect_btn.setToolTip("Read the TIFF and LimeSegParams.xml chosen above, "
                                   "show what was found and copy it into the fields.")
        row.addWidget(self.detect_btn); row.addStretch()
        self.info = QLabel("Choose the files above, then press 'Detect now' to preview.")
        self.info.setWordWrap(True)
        self.info.setStyleSheet("color:gray;font-size:11px;")
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        for w in (self.auto_cb, self.xy_pixel, self.z_step): g.addWidget(w)
        g.addLayout(row); g.addWidget(self.info)
        self.warn = QLabel(""); self.warn.setWordWrap(True)
        self.warn.setStyleSheet("color:#c0392b;font-size:11px;")
        g.addWidget(self.warn)
        self._last = None
        self.auto_cb.toggled.connect(self._toggled)
        self.detect_btn.clicked.connect(self.detect)
        self.xy_pixel.spin.valueChanged.connect(self._check_manual)
        self.z_step.spin.valueChanged.connect(self._check_manual)
        self._toggled(True)

    def _check_manual(self, *_):
        """In manual mode, warn if z/xy disagrees with the detected ZScale."""
        msg = ""
        if not self.auto and self._last is not None and self.xy_pixel.value > 0:
            zs = self.z_step.value / self.xy_pixel.value
            ref = self._last["zscale"]
            if abs(zs - ref) / ref > 0.02:
                msg = (f"! Manual ZScale = {zs:.4f} differs from detected {ref:.4f} "
                       f"({self._last['source']}). Masks will be placed with {zs:.4f}.")
        self.warn.setText(msg)

    def _toggled(self, auto):
        self.xy_pixel.setEnabled(not auto); self.z_step.setEnabled(not auto)
        if not auto and (self._get_tif() or self._get_ply()):
            self.detect()          # pre-fill manual fields with detected values
        self._check_manual()

    def detect(self):
        try:
            d = detect_scale(self._get_ply(), self._get_tif())
        except Exception as e:
            self.info.setText(f"Detection failed: {e}"); return None
        self._last = d
        self.xy_pixel.spin.setValue(d["xy"]); self.z_step.spin.setValue(d["z"])
        txt = describe_scale(d)
        if not self.auto_cb.isChecked():
            txt += "\n(copied into the manual fields — edit if needed)"
        self.info.setText(txt)
        self.info.setStyleSheet("font-size:11px;" + ("color:#c0392b;" if d["warnings"]
                                                     else "color:gray;"))
        self._check_manual()
        return d

    @property
    def auto(self): return self.auto_cb.isChecked()

    def kwargs(self):
        """xy_pixel_um / z_step_um for the step functions (None = auto)."""
        if self.auto:
            return dict(xy_pixel_um=None, z_step_um=None)
        return dict(xy_pixel_um=self.xy_pixel.value, z_step_um=self.z_step.value)


class ChannelList(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self); lay.setContentsMargins(0,0,0,0); lay.setSpacing(4)
        lay.addWidget(QLabel("Channel names  (double-click to rename):"))
        self.lw = QListWidget(); self.lw.setFixedHeight(100)
        self.lw.itemDoubleClicked.connect(self._rename)
        lay.addWidget(self.lw)
        br = QHBoxLayout(); br.setSpacing(6)
        for lbl, fn in [("+ Add",self._add),("- Remove",self._remove),
                         ("Rename",lambda:self._rename(self.lw.currentItem())),
                         ("Clear",self.lw.clear)]:
            b = QPushButton(lbl); b.clicked.connect(fn); br.addWidget(b)
        lay.addLayout(br)

    def _add(self): self.lw.addItem(f"ch{self.lw.count()+1}")
    def _remove(self):
        r = self.lw.currentRow()
        if r >= 0: self.lw.takeItem(r)
    def _rename(self, item):
        if not item: return
        name, ok = QInputDialog.getText(self,"Rename","Name:",text=item.text())
        if ok and name.strip(): item.setText(name.strip())
    def set_names(self, names):
        self.lw.clear()
        for n in names: self.lw.addItem(n)
    @property
    def names(self): return [self.lw.item(i).text() for i in range(self.lw.count())]


# ── step panels ───────────────────────────────────────────────────────────────

class Step0Panel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self); lay.setSpacing(10)

        grp = QGroupBox("Step 0 · Diagnose Coordinate Alignment")
        g = QVBoxLayout(grp); g.setSpacing(8)
        self.ply_file   = BrowseRow("Single cell .ply:",   "open_file", "PLY (*.ply)")
        self.mask_file  = BrowseRow("Cell mask .npz:",     "open_file", "NPZ (*.npz)")
        self.source_tif = BrowseRow("Source hyperstack:",  "open_file", "TIFF (*.tif *.tiff)")
        self.output_tif = BrowseRow("Output cell TIF:",    "open_file", "TIFF (*.tif *.tiff)")
        self.output_png = BrowseRow("Save diagnosis PNG:", "save_file", "PNG (*.png)")
        self.channel    = SpinRow("Channel index:", 0, 32, 1, 0, 0,
                                  "Which channel (0-based) to visualise.")
        note = QLabel("Run on a single cell to verify alignment before processing "
                      "the full dataset. Off by default — tick manually.")
        note.setWordWrap(True); note.setStyleSheet("color:gray;font-size:11px;")
        for w in [self.ply_file,self.mask_file,self.source_tif,
                  self.output_tif,self.output_png,
                  self.channel,note]:
            g.addWidget(w)
        lay.addWidget(grp)
        self.scale = ScaleBox(lambda: self.ply_file.path, lambda: self.source_tif.path)
        lay.addWidget(self.scale); lay.addStretch()

    def validate(self):
        for attr,label in [("ply_file","PLY"),("mask_file","mask .npz"),
                            ("source_tif","source TIFF"),("output_tif","output TIF"),
                            ("output_png","output PNG")]:
            if not getattr(self,attr).path:
                return f"Step 0: {label} is required."
        return None

    def get_kwargs(self):
        return dict(ply_path=self.ply_file.path, mask_path=self.mask_file.path,
                    source_path=self.source_tif.path, output_path=self.output_tif.path,
                    channel=int(self.channel.value),
                    save_path=self.output_png.path,
                    auto_scale=self.scale.auto, **self.scale.kwargs())


class Step1Panel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self); lay.setSpacing(10)
        grp = QGroupBox("Step 1 · Combine PLYs")
        g = QVBoxLayout(grp); g.setSpacing(8)
        self.input_folder = BrowseRow("PLY root folder:",    "folder")
        self.output_ply   = BrowseRow("Combined output .ply:","save_file","PLY (*.ply)")
        note = QLabel("Recursively finds every .ply and merges into one mesh.")
        note.setWordWrap(True); note.setStyleSheet("color:gray;font-size:11px;")
        for w in [self.input_folder,self.output_ply,note]: g.addWidget(w)
        lay.addWidget(grp); lay.addStretch()

    def validate(self):
        if not self.input_folder.path: return "Step 1: PLY root folder required."
        if not self.output_ply.path:   return "Step 1: output .ply path required."
        return None

    def get_kwargs(self):
        return dict(input_folder=self.input_folder.path, output_path=self.output_ply.path)


class Step2Panel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self); lay.setSpacing(10)

        pg = QGroupBox("Step 2 · Voxelise Cells — Paths")
        g = QVBoxLayout(pg); g.setSpacing(8)
        self.ply_folder  = BrowseRow("Cell .ply folder:",   "folder")
        self.image_path  = BrowseRow("Hyperstack TIFF:",    "open_file","TIFF (*.tif *.tiff)")
        self.mask_folder = BrowseRow("Output mask folder:", "folder")
        for w in [self.ply_folder,self.image_path,self.mask_folder]: g.addWidget(w)
        lay.addWidget(pg)

        self.scale = ScaleBox(lambda: self.ply_folder.path, lambda: self.image_path.path)
        note = QLabel(
            "PLY convention (LimeSeg):  x,y -> pixel indices  |  z = slice_index * ZScale.\n"
            "Auto: ZScale from LimeSegParams.xml (else TIFF z/xy), um sizes from the TIFF.\n"
            "Manual: ZScale = z_step / xy_pixel exactly as entered.")
        note.setWordWrap(True); note.setStyleSheet("color:gray;font-size:11px;")
        self.scale.layout().addWidget(note)
        lay.addWidget(self.scale); lay.addStretch()

    def validate(self):
        if not self.ply_folder.path:  return "Step 2: cell .ply folder required."
        if not self.image_path.path:  return "Step 2: hyperstack TIFF required."
        if not self.mask_folder.path: return "Step 2: output mask folder required."
        return None

    def get_kwargs(self):
        return dict(ply_folder=self.ply_folder.path, image_path=self.image_path.path,
                    output_mask_folder=self.mask_folder.path,
                    **self._scale_kwargs())

    def _scale_kwargs(self):
        if self.scale.auto:
            return dict(xy_pixel_um=None, z_step_um=None)
        xy, z = self.scale.xy_pixel.value, self.scale.z_step.value
        # force ZScale so a LimeSegParams.xml value cannot override manual input
        return dict(xy_pixel_um=xy, z_step_um=z, zscale=z / xy)


class Step3Panel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self); lay.setSpacing(10)

        pg = QGroupBox("Step 3 · Extract Channel TIFs — Paths")
        g = QVBoxLayout(pg); g.setSpacing(8)
        self.mask_folder   = BrowseRow("Mask folder (.npz):","folder")
        self.image_path    = BrowseRow("Hyperstack TIFF:",   "open_file","TIFF (*.tif *.tiff)")
        self.output_folder = BrowseRow("Output folder:",     "folder")
        for w in [self.mask_folder,self.image_path,self.output_folder]: g.addWidget(w)
        lay.addWidget(pg)

        cg = QGroupBox("Channel Names")
        g2 = QVBoxLayout(cg); g2.setSpacing(6)
        btn = QPushButton("Auto-detect channels from TIFF")
        btn.clicked.connect(self._detect)
        self.ch_list = ChannelList()
        note = QLabel("Output: {cell}/{cell}_{channel}.tif — full Z,Y,X size.")
        note.setStyleSheet("color:gray;font-size:11px;")
        for w in [btn,self.ch_list,note]: g2.addWidget(w)
        lay.addWidget(cg); lay.addStretch()

    def _detect(self):
        if not self.image_path.path:
            QMessageBox.warning(self,"No image","Select the hyperstack TIFF first.")
            return
        try:
            n = get_channel_count(self.image_path.path)
            self.ch_list.set_names([f"ch{i+1}" for i in range(n)])
            QMessageBox.information(self,"Detected",f"Found {n} channel(s).")
        except Exception as e:
            QMessageBox.critical(self,"Error",str(e))

    def validate(self):
        if not self.mask_folder.path:   return "Step 3: mask folder required."
        if not self.image_path.path:    return "Step 3: hyperstack TIFF required."
        if not self.output_folder.path: return "Step 3: output folder required."
        if not self.ch_list.names:      return "Step 3: add at least one channel name."
        return None

    def get_kwargs(self):
        return dict(mask_folder=self.mask_folder.path, image_path=self.image_path.path,
                    output_folder=self.output_folder.path, channel_names=self.ch_list.names)


class Step4Panel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self); lay.setSpacing(10)

        pg = QGroupBox("Step 4 · Measure Intensities & Volume — Paths")
        g = QVBoxLayout(pg); g.setSpacing(8)
        self.mask_folder = BrowseRow("Mask folder (.npz):","folder")
        self.image_path  = BrowseRow("Hyperstack TIFF:",  "open_file","TIFF (*.tif *.tiff)")
        self.output_csv  = BrowseRow("Output CSV:",       "save_file","CSV (*.csv)")
        for w in [self.mask_folder,self.image_path,self.output_csv]: g.addWidget(w)
        lay.addWidget(pg)

        vg = QGroupBox("Voxel Size for Volume Calculation")
        g2 = QVBoxLayout(vg); g2.setSpacing(8)
        self.use_meta = QCheckBox("Read voxel size from .npz metadata (recommended)")
        self.use_meta.setChecked(True)
        self.use_meta.stateChanged.connect(self._toggle)
        self.xy_pixel = SpinRow("XY pixel size (um):",0.001,10.0,0.001,4,0.162,
                                "Override — uncheck checkbox to enable.")
        self.z_step   = SpinRow("Z step size (um):",0.01,100.0,0.1,4,1.0,
                                "Override — uncheck checkbox to enable.")
        note = QLabel("volume_um3 = voxel_count × xy_pixel² × z_step")
        note.setStyleSheet("color:gray;font-size:11px;")
        for w in [self.use_meta,self.xy_pixel,self.z_step,note]: g2.addWidget(w)
        lay.addWidget(vg); self._toggle()

        cg = QGroupBox("Channel Names to Measure")
        g3 = QVBoxLayout(cg); g3.setSpacing(6)
        btn = QPushButton("Auto-detect channels from TIFF")
        btn.clicked.connect(self._detect)
        self.ch_list = ChannelList()
        note2 = QLabel("CSV: cell_name | volume_voxels | volume_um3 | "
                        "{ch}_mean | {ch}_total")
        note2.setStyleSheet("color:gray;font-size:11px;")
        for w in [btn,self.ch_list,note2]: g3.addWidget(w)
        lay.addWidget(cg); lay.addStretch()

    def _toggle(self):
        on = not self.use_meta.isChecked()
        self.xy_pixel.setEnabled(on); self.z_step.setEnabled(on)

    def _detect(self):
        if not self.image_path.path:
            QMessageBox.warning(self,"No image","Select the hyperstack TIFF first.")
            return
        try:
            n = get_channel_count(self.image_path.path)
            self.ch_list.set_names([f"ch{i+1}" for i in range(n)])
            QMessageBox.information(self,"Detected",f"Found {n} channel(s).")
        except Exception as e:
            QMessageBox.critical(self,"Error",str(e))

    def validate(self):
        if not self.mask_folder.path: return "Step 4: mask folder required."
        if not self.image_path.path:  return "Step 4: hyperstack TIFF required."
        if not self.output_csv.path:  return "Step 4: output CSV required."
        if not self.ch_list.names:    return "Step 4: add at least one channel name."
        return None

    def get_kwargs(self):
        use = self.use_meta.isChecked()
        return dict(mask_folder=self.mask_folder.path, image_path=self.image_path.path,
                    output_csv=self.output_csv.path, channel_names=self.ch_list.names,
                    xy_pixel_um=None if use else self.xy_pixel.value,
                    z_step_um=None   if use else self.z_step.value)


# ── worker ────────────────────────────────────────────────────────────────────

class Worker(QThread):
    log_sig  = Signal(str)
    done_sig = Signal(bool, str)

    def __init__(self, steps, parent=None):
        super().__init__(parent)
        self.steps = steps

    def _cb(self, cur, tot, msg):
        self.log_sig.emit(f"    {msg}")

    def run(self):
        for name, func, kwargs in self.steps:
            self.log_sig.emit(f"\n  {name}")
            try:
                func(**kwargs, progress_callback=self._cb)
                self.log_sig.emit(f"  {name} done.")
            except Exception:
                self.done_sig.emit(False, f"{name} failed:\n{traceback.format_exc()}")
                return
        self.done_sig.emit(True, "All selected steps completed.")


# ── main window ───────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Cell Microscopy Pipeline")
        self.resize(960, 760)
        self._worker = None
        self._build()

    def _build(self):
        root = QWidget(); self.setCentralWidget(root)
        rl = QVBoxLayout(root); rl.setSpacing(8); rl.setContentsMargins(12,12,12,12)

        split = QSplitter(Qt.Horizontal); split.setChildrenCollapsible(False)

        # Left panel
        left = QFrame(); left.setFrameShape(QFrame.StyledPanel); left.setFixedWidth(205)
        ll = QVBoxLayout(left); ll.setSpacing(10)
        ll.addWidget(QLabel("<b>Steps to run</b>"))
        self.cb0 = QCheckBox("0 · Diagnose")
        self.cb1 = QCheckBox("1 · Combine PLYs")
        self.cb2 = QCheckBox("2 · Voxelise Cells")
        self.cb3 = QCheckBox("3 · Extract TIFs")
        self.cb4 = QCheckBox("4 · Measure")
        self.cb0.setChecked(False)
        for cb in (self.cb1,self.cb2,self.cb3,self.cb4): cb.setChecked(True)
        for cb in (self.cb0,self.cb1,self.cb2,self.cb3,self.cb4): ll.addWidget(cb)
        ll.addStretch()
        self.run_btn = QPushButton("Run Selected"); self.run_btn.setFixedHeight(36)
        self.all_btn = QPushButton("Run All");      self.all_btn.setFixedHeight(36)
        self.run_btn.clicked.connect(self._run)
        self.all_btn.clicked.connect(self._run_all)
        ll.addWidget(self.run_btn); ll.addWidget(self.all_btn)

        # Tabs
        self.tabs = QTabWidget()
        self.p0 = Step0Panel(); self.p1 = Step1Panel()
        self.p2 = Step2Panel(); self.p3 = Step3Panel(); self.p4 = Step4Panel()
        self.tabs.addTab(self.p0,"0 · Diagnose")
        self.tabs.addTab(self.p1,"1 · Combine PLYs")
        self.tabs.addTab(self.p2,"2 · Voxelise")
        self.tabs.addTab(self.p3,"3 · Extract TIFs")
        self.tabs.addTab(self.p4,"4 · Measure")

        split.addWidget(left); split.addWidget(self.tabs); split.setStretchFactor(1,1)

        self.prog = QProgressBar(); self.prog.setRange(0,0)
        self.prog.setVisible(False); self.prog.setFixedHeight(6)

        self.log = QTextEdit(); self.log.setReadOnly(True)
        self.log.setFont(QFont("Menlo",11)); self.log.setMinimumHeight(180)

        hdr = QHBoxLayout(); hdr.addWidget(QLabel("<b>Log</b>")); hdr.addStretch()
        clr = QPushButton("Clear"); clr.setFixedWidth(60)
        clr.clicked.connect(self.log.clear); hdr.addWidget(clr)

        rl.addWidget(split,3); rl.addWidget(self.prog)
        rl.addLayout(hdr);     rl.addWidget(self.log,1)

    def _log(self, msg):
        self.log.append(msg); self.log.moveCursor(QTextCursor.End)

    def _set_running(self, on):
        self.run_btn.setEnabled(not on); self.all_btn.setEnabled(not on)
        self.prog.setVisible(on)

    def _run_all(self):
        for cb in (self.cb1,self.cb2,self.cb3,self.cb4): cb.setChecked(True)
        self.cb0.setChecked(False)
        self._run()

    def _run(self):
        if self._worker and self._worker.isRunning(): return

        checks = [
            (self.cb0,"Step 0 — Diagnose",       run_diagnosis,    self.p0),
            (self.cb1,"Step 1 — Combine PLYs",   combine_plys,     self.p1),
            (self.cb2,"Step 2 — Voxelise Cells", voxelise_cells,   self.p2),
            (self.cb3,"Step 3 — Extract TIFs",   extract_and_save, self.p3),
            (self.cb4,"Step 4 — Measure",        measure_cells,    self.p4),
        ]
        steps = []
        for idx,(cb,name,func,panel) in enumerate(checks):
            if not cb.isChecked(): continue
            err = panel.validate()
            if err:
                QMessageBox.warning(self,"Missing input",err)
                self.tabs.setCurrentIndex(idx); return
            steps.append((name,func,panel.get_kwargs()))

        if not steps:
            QMessageBox.information(self,"Nothing to do","Tick at least one step."); return

        self._log("─"*60); self._log(f"Running {len(steps)} step(s)…")
        self._set_running(True)
        self._worker = Worker(steps, parent=self)
        self._worker.log_sig.connect(self._log)
        self._worker.done_sig.connect(self._done)
        self._worker.start()

    @Slot(bool,str)
    def _done(self, ok, msg):
        self._log(f"\n{'OK' if ok else 'FAILED'}  {msg}")
        self._set_running(False)
        if not ok: QMessageBox.critical(self,"Pipeline error",msg)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Cell Microscopy Pipeline")
    # Keep a reference: a bare MainWindow().show() lets Python delete the window
    # immediately, so nothing appears (seen with PySide6 6.11 / Python 3.14).
    win = MainWindow()
    win.show(); win.raise_(); win.activateWindow()   # bring to front on macOS
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
