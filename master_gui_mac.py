"""
master_gui.py
─────────────
PySide6 GUI for the Cell Microscopy Pipeline.

  Step 0 · Diagnose        — diagnose_pipeline.py
  Step 1 · Combine PLYs    — step1_combine_ply.py
  Step 2 · Voxelise Cells  — step2_voxelise.py
  Step 3 · Extract TIFs    — step3_extract_tifs.py
  Step 4 · Measure         — step4_measure.py

Usage:  python master_gui.py

Platform: macOS
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path
from typing import Callable

from PySide6.QtCore    import Qt, QThread, Signal, Slot
from PySide6.QtGui     import QColor, QFont, QTextCursor
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QColorDialog, QDoubleSpinBox,
    QFileDialog, QFrame, QGroupBox, QHBoxLayout, QInputDialog,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QSplitter, QTabWidget, QTextEdit, QVBoxLayout, QWidget,
)

# Lazy imports — heavy deps (open3d, trimesh, cv2, matplotlib) load only
# when a step is first run, not at GUI startup. Keeps launch instant.
import importlib
_mods = {}
def _load(mod, *names):
    if mod not in _mods:
        _mods[mod] = importlib.import_module(mod)
    return tuple(getattr(_mods[mod], n) for n in names) if len(names) > 1            else getattr(_mods[mod], names[0])

def combine_plys(*a, **kw):
    return _load("step1_combine_ply",  "combine_plys")(*a, **kw)
def voxelise_cells(*a, **kw):
    return _load("step2_voxelise",     "voxelise_cells")(*a, **kw)
def extract_and_save(*a, **kw):
    return _load("step3_extract_tifs", "extract_and_save")(*a, **kw)
def get_channel_count(*a, **kw):
    return _load("step3_extract_tifs", "get_channel_count")(*a, **kw)
def measure_cells(*a, **kw):
    return _load("step4_measure",      "measure_cells")(*a, **kw)
def run_diagnosis(*a, **kw):
    return _load("diagnose_pipeline",  "run_diagnosis")(*a, **kw)


# ═══════════════════════════════════════════════════════════════════════════ #
#  Reusable widgets                                                           #
# ═══════════════════════════════════════════════════════════════════════════ #

class BrowseRow(QWidget):
    def __init__(self, label: str, mode: str = "folder",
                 file_filter: str = "", parent=None):
        super().__init__(parent)
        self._mode, self._filter = mode, file_filter
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        lbl = QLabel(label)
        lbl.setFixedWidth(170)
        self.edit = QLineEdit()
        self.edit.setPlaceholderText("Click Browse… or type a path")
        btn = QPushButton("Browse…")
        btn.setFixedWidth(80)
        btn.clicked.connect(self._browse)
        row.addWidget(lbl)
        row.addWidget(self.edit, 1)
        row.addWidget(btn)

    def _browse(self):
        if self._mode == "folder":
            p = QFileDialog.getExistingDirectory(self, "Select folder")
        elif self._mode == "open_file":
            p, _ = QFileDialog.getOpenFileName(self, "Open file",
                                               filter=self._filter)
        else:
            p, _ = QFileDialog.getSaveFileName(self, "Save file as",
                                               filter=self._filter)
        if p:
            self.edit.setText(p)

    @property
    def path(self) -> str:
        return self.edit.text().strip()


class SpinRow(QWidget):
    def __init__(self, label: str, lo: float, hi: float,
                 step: float, decimals: int, default: float,
                 tooltip: str = "", parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        lbl = QLabel(label)
        lbl.setFixedWidth(170)
        self.spin = QDoubleSpinBox()
        self.spin.setRange(lo, hi)
        self.spin.setSingleStep(step)
        self.spin.setDecimals(decimals)
        self.spin.setValue(default)
        if tooltip:
            self.spin.setToolTip(tooltip)
        row.addWidget(lbl)
        row.addWidget(self.spin)
        row.addStretch()

    @property
    def value(self) -> float:
        return self.spin.value()


class ChannelListWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(QLabel("Channel names  (double-click to rename):"))
        self.list_w = QListWidget()
        self.list_w.setFixedHeight(100)
        self.list_w.itemDoubleClicked.connect(self._rename)
        layout.addWidget(self.list_w)
        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        for label, slot in [
            ("+ Add",    self._add),
            ("- Remove", self._remove),
            ("Rename",   lambda: self._rename(self.list_w.currentItem())),
            ("Clear",    self.list_w.clear),
        ]:
            b = QPushButton(label)
            b.clicked.connect(slot)
            btn_row.addWidget(b)
        layout.addLayout(btn_row)

    def _add(self):
        self.list_w.addItem(f"ch{self.list_w.count() + 1}")

    def _remove(self):
        r = self.list_w.currentRow()
        if r >= 0:
            self.list_w.takeItem(r)

    def _rename(self, item: QListWidgetItem | None):
        if item is None:
            return
        name, ok = QInputDialog.getText(
            self, "Rename channel", "Name:", text=item.text())
        if ok and name.strip():
            item.setText(name.strip())

    def set_names(self, names: list[str]):
        self.list_w.clear()
        for n in names:
            self.list_w.addItem(n)

    @property
    def names(self) -> list[str]:
        return [self.list_w.item(i).text()
                for i in range(self.list_w.count())]



# ═══════════════════════════════════════════════════════════════════════════ #
#  Step 0 — Diagnose                                                          #
# ═══════════════════════════════════════════════════════════════════════════ #

class Step0Panel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        paths_grp = QGroupBox("Step 0 · Diagnose Coordinate Alignment — Paths")
        pg = QVBoxLayout(paths_grp)
        pg.setSpacing(8)

        self.ply_file    = BrowseRow("Single cell .ply:",  "open_file",
                                     "PLY files (*.ply)")
        self.mask_file   = BrowseRow("Cell mask .npz:",    "open_file",
                                     "NPZ files (*.npz)")
        self.source_tif  = BrowseRow("Source hyperstack:", "open_file",
                                     "TIFF files (*.tif *.tiff)")
        self.output_tif  = BrowseRow("Output cell TIF:",   "open_file",
                                     "TIFF files (*.tif *.tiff)")
        self.output_png  = BrowseRow("Save diagnosis PNG:", "save_file",
                                     "PNG files (*.png)")

        pg.addWidget(self.ply_file)
        pg.addWidget(self.mask_file)
        pg.addWidget(self.source_tif)
        pg.addWidget(self.output_tif)
        pg.addWidget(self.output_png)
        layout.addWidget(paths_grp)

        opts_grp = QGroupBox("Options")
        og = QVBoxLayout(opts_grp)
        og.setSpacing(8)

        self.channel = SpinRow(
            "Channel index:", 0, 32, 1, 0, 0,
            "Which channel (0-based) to use for visual comparison."
        )
        self.xy_pixel = SpinRow(
            "XY pixel size (um):", 0.001, 10.0, 0.001, 4, 0.162,
            "XY pixel size in um — same value as used in Step 2.\n"
            "Used to compute ZScale = z_step / xy_pixel."
        )
        self.z_step = SpinRow(
            "Z step size (um):", 0.01, 100.0, 0.1, 4, 1.0,
            "Z step in um — same value as used in Step 2.\n"
            "Used to compute ZScale = z_step / xy_pixel."
        )

        note = QLabel(
            "Compares PLY bounding box, mask placement, and output TIF "
            "against the source image in XY, XZ, and YZ projections.\n"
            "Run this on a single cell to verify coordinate alignment "
            "before processing the full dataset."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: gray; font-size: 11px;")

        og.addWidget(self.channel)
        og.addWidget(self.xy_pixel)
        og.addWidget(self.z_step)
        og.addWidget(note)
        layout.addWidget(opts_grp)
        layout.addStretch()

    def validate(self) -> str | None:
        if not self.ply_file.path:
            return "Step 0: single cell .ply file is required."
        if not self.mask_file.path:
            return "Step 0: cell mask .npz file is required."
        if not self.source_tif.path:
            return "Step 0: source hyperstack TIFF is required."
        if not self.output_tif.path:
            return "Step 0: output cell TIF is required."
        if not self.output_png.path:
            return "Step 0: output PNG path is required."
        return None

    def get_kwargs(self) -> dict:
        return {
            "ply_path"    : self.ply_file.path,
            "mask_path"   : self.mask_file.path,
            "source_path" : self.source_tif.path,
            "output_path" : self.output_tif.path,
            "channel"     : int(self.channel.value),
            "xy_pixel_um" : self.xy_pixel.value,
            "z_step_um"   : self.z_step.value,
            "save_path"   : self.output_png.path,
        }


# ═══════════════════════════════════════════════════════════════════════════ #
#  Step panels                                                                #
# ═══════════════════════════════════════════════════════════════════════════ #

_FOLDER_PALETTE = [
    (220, 50, 50), (50, 100, 220), (50, 180, 50), (220, 150, 50),
    (150, 50, 220), (50, 200, 200), (220, 220, 50), (220, 100, 200),
    (100, 180, 100), (180, 100, 50),
]


class FolderEntry(QWidget):
    """One row: colour swatch + path + Browse + Remove."""
    removed = Signal(object)

    def __init__(self, colour: tuple, parent=None):
        super().__init__(parent)
        self._colour = colour
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0); row.setSpacing(6)
        self.colour_btn = QPushButton()
        self.colour_btn.setFixedSize(26, 26)
        self.colour_btn.setToolTip("Click to change colour")
        self.colour_btn.clicked.connect(self._pick)
        self._refresh_swatch()
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("Folder path")
        browse = QPushButton("Browse…"); browse.setFixedWidth(72)
        browse.clicked.connect(self._browse)
        remove = QPushButton("✕"); remove.setFixedWidth(28)
        remove.setStyleSheet("color:red;")
        remove.clicked.connect(lambda: self.removed.emit(self))
        row.addWidget(self.colour_btn)
        row.addWidget(self.path_edit, 1)
        row.addWidget(browse)
        row.addWidget(remove)

    def _refresh_swatch(self):
        r, g, b = self._colour
        self.colour_btn.setStyleSheet(
            f"background-color:rgb({r},{g},{b});border:1px solid #777;")

    def _pick(self):
        c = QColorDialog.getColor(QColor(*self._colour), self, "Folder colour")
        if c.isValid():
            self._colour = (c.red(), c.green(), c.blue())
            self._refresh_swatch()

    def _browse(self):
        p = QFileDialog.getExistingDirectory(self, "Select PLY folder")
        if p: self.path_edit.setText(p)

    @property
    def path(self) -> str: return self.path_edit.text().strip()
    @property
    def colour(self) -> tuple: return self._colour


class Step1Panel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self); layout.setSpacing(10)

        grp = QGroupBox("Step 1 · Combine PLYs — Input Folders")
        g   = QVBoxLayout(grp); g.setSpacing(8)

        info = QLabel(
            "Add one or more folders (each searched recursively for .ply files). "
            "All cells from a folder share the colour shown on the left. "
            "Click a colour swatch to customise it."
        )
        info.setWordWrap(True)
        info.setStyleSheet("color:gray;font-size:11px;")
        g.addWidget(info)

        self._entries: list[FolderEntry] = []
        self._list_widget = QWidget()
        self._list_layout = QVBoxLayout(self._list_widget)
        self._list_layout.setContentsMargins(0, 0, 0, 0)
        self._list_layout.setSpacing(4)
        self._list_layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._list_widget)
        scroll.setMinimumHeight(120); scroll.setMaximumHeight(220)
        g.addWidget(scroll)

        add_btn = QPushButton("＋  Add folder")
        add_btn.clicked.connect(self._add_entry)
        g.addWidget(add_btn)
        layout.addWidget(grp)

        out_grp = QGroupBox("Output")
        og = QVBoxLayout(out_grp); og.setSpacing(6)
        self.output_ply = BrowseRow("Combined output .ply:", "save_file",
                                    "PLY files (*.ply)")
        og.addWidget(self.output_ply)
        layout.addWidget(out_grp)
        layout.addStretch()

        self._add_entry(); self._add_entry()

    def _add_entry(self):
        colour = _FOLDER_PALETTE[len(self._entries) % len(_FOLDER_PALETTE)]
        entry  = FolderEntry(colour, self)
        entry.removed.connect(self._remove_entry)
        self._entries.append(entry)
        self._list_layout.insertWidget(self._list_layout.count() - 1, entry)

    def _remove_entry(self, entry):
        if len(self._entries) <= 1: return
        self._entries.remove(entry)
        entry.setParent(None); entry.deleteLater()

    def validate(self) -> str | None:
        if not self.output_ply.path:
            return "Step 1: output .ply path is required."
        if not any(e.path for e in self._entries):
            return "Step 1: at least one input folder is required."
        return None

    def get_kwargs(self) -> dict:
        filled = [e for e in self._entries if e.path]
        return {
            "input_folders": [e.path   for e in filled],
            "output_path"  : self.output_ply.path,
            "folder_colors": [e.colour for e in filled],
        }


class Step2Panel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        paths_grp = QGroupBox("Step 2 · Voxelise Cells — Paths")
        pg = QVBoxLayout(paths_grp)
        pg.setSpacing(8)
        self.ply_folder  = BrowseRow("Cell .ply folder:",   "folder")
        self.image_path  = BrowseRow("Hyperstack TIFF:",    "open_file",
                                     "TIFF files (*.tif *.tiff)")
        self.mask_folder = BrowseRow("Output mask folder:", "folder")
        pg.addWidget(self.ply_folder)
        pg.addWidget(self.image_path)
        pg.addWidget(self.mask_folder)
        layout.addWidget(paths_grp)

        vox_grp = QGroupBox("Physical Pixel / Voxel Size")
        vg = QVBoxLayout(vox_grp)
        vg.setSpacing(8)
        self.xy_pixel = SpinRow(
            "XY pixel size (um):", 0.001, 10.0, 0.001, 4, 0.162,
            "Physical size of one XY pixel in micrometres.\n"
            "Stored as metadata in .npz for Step 4 volume calculation.\n"
            "PLY x/y are already in pixel units — not used for coordinate conversion.\n"
            "Example: 0.162 um for a 60x / 1.4 NA objective."
        )
        self.z_step = SpinRow(
            "Z step size (um):", 0.01, 100.0, 0.1, 4, 1.0,
            "Physical distance between Z slices in micrometres.\n"
            "PLY z coordinates are in XY-pixel units (not um, not slices).\n"
            "Slice index = ply_z / ZScale, where ZScale = z_step / xy_pixel.\n"
            "Also stored in .npz for Step 4 volume calculation."
        )
        note = QLabel(
            "PLY convention (LimeSeg):  x, y -> pixel indices  |  "
            "z -> XY pixel units (NOT µm, NOT slices)\n"
            "Z conversion: z_slice = ply_z / ZScale  "
            "where ZScale = z_step / xy_pixel\n"
            "Example: ZScale = 1.0 / 0.162 = 6.17  ->  "
            "ply_z=63 maps to slice 63/6.17 ≈ 10"
        )
        note.setStyleSheet("color: gray; font-size: 11px;")
        note.setWordWrap(True)
        vg.addWidget(self.xy_pixel)
        vg.addWidget(self.z_step)
        vg.addWidget(note)
        layout.addWidget(vox_grp)
        layout.addStretch()

    def validate(self) -> str | None:
        if not self.ply_folder.path:
            return "Step 2: cell .ply folder is required."
        if not self.image_path.path:
            return "Step 2: hyperstack TIFF is required."
        if not self.mask_folder.path:
            return "Step 2: output mask folder is required."
        return None

    def get_kwargs(self) -> dict:
        return {
            "ply_folder"        : self.ply_folder.path,
            "image_path"        : self.image_path.path,
            "output_mask_folder": self.mask_folder.path,
            "xy_pixel_um"       : self.xy_pixel.value,
            "z_step_um"         : self.z_step.value,
        }


class Step3Panel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        paths_grp = QGroupBox("Step 3 · Extract Channel TIFs — Paths")
        pg = QVBoxLayout(paths_grp)
        pg.setSpacing(8)
        self.mask_folder   = BrowseRow("Mask folder (.npz):", "folder")
        self.image_path    = BrowseRow("Hyperstack TIFF:",    "open_file",
                                       "TIFF files (*.tif *.tiff)")
        self.output_folder = BrowseRow("Output folder:",      "folder")
        pg.addWidget(self.mask_folder)
        pg.addWidget(self.image_path)
        pg.addWidget(self.output_folder)
        layout.addWidget(paths_grp)

        ch_grp = QGroupBox("Channel Names")
        cg = QVBoxLayout(ch_grp)
        cg.setSpacing(6)
        detect_btn = QPushButton("Auto-detect channels from TIFF")
        detect_btn.clicked.connect(self._detect_channels)
        self.ch_list = ChannelListWidget()
        note = QLabel(
            "Output TIFs match the full source image dimensions (Z, Y, X).\n"
            "Non-cell voxels are zero. One TIF per channel per cell."
        )
        note.setStyleSheet("color: gray; font-size: 11px;")
        cg.addWidget(detect_btn)
        cg.addWidget(self.ch_list)
        cg.addWidget(note)
        layout.addWidget(ch_grp)
        layout.addStretch()

    def _detect_channels(self):
        path = self.image_path.path
        if not path:
            QMessageBox.warning(self, "No image",
                                "Please select the hyperstack TIFF first.")
            return
        try:
            n = get_channel_count(path)
            self.ch_list.set_names([f"ch{i+1}" for i in range(n)])
            QMessageBox.information(self, "Channels detected",
                f"Found {n} channel(s). Rename them as needed.")
        except Exception as exc:
            QMessageBox.critical(self, "Error reading TIFF", str(exc))

    def validate(self) -> str | None:
        if not self.mask_folder.path:
            return "Step 3: mask folder is required."
        if not self.image_path.path:
            return "Step 3: hyperstack TIFF is required."
        if not self.output_folder.path:
            return "Step 3: output folder is required."
        if not self.ch_list.names:
            return "Step 3: add at least one channel name."
        return None

    def get_kwargs(self) -> dict:
        return {
            "mask_folder"  : self.mask_folder.path,
            "image_path"   : self.image_path.path,
            "output_folder": self.output_folder.path,
            "channel_names": self.ch_list.names,
        }


class Step4Panel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        paths_grp = QGroupBox("Step 4 · Measure Intensities & Volume — Paths")
        pg = QVBoxLayout(paths_grp)
        pg.setSpacing(8)
        self.mask_folder = BrowseRow("Mask folder (.npz):", "folder")
        self.image_path  = BrowseRow("Hyperstack TIFF:",   "open_file",
                                     "TIFF files (*.tif *.tiff)")
        self.output_csv  = BrowseRow("Output CSV:",        "save_file",
                                     "CSV files (*.csv)")
        pg.addWidget(self.mask_folder)
        pg.addWidget(self.image_path)
        pg.addWidget(self.output_csv)
        layout.addWidget(paths_grp)

        vox_grp = QGroupBox("Voxel Size for Volume Calculation")
        vg = QVBoxLayout(vox_grp)
        vg.setSpacing(8)
        self.use_npz_meta = QCheckBox(
            "Read voxel size from .npz metadata (recommended)"
        )
        self.use_npz_meta.setChecked(True)
        self.use_npz_meta.stateChanged.connect(self._toggle_spin)
        self.xy_pixel = SpinRow(
            "XY pixel size (um):", 0.001, 10.0, 0.001, 4, 0.162,
            "Override XY pixel size. Leave checkbox ticked to use value from .npz."
        )
        self.z_step = SpinRow(
            "Z step size (um):", 0.01, 100.0, 0.1, 4, 1.0,
            "Override Z step size. Leave checkbox ticked to use value from .npz."
        )
        note_vol = QLabel(
            "Voxel volume (um3) = xy_pixel^2 x z_step\n"
            "Cell volume (um3)  = voxel count x voxel volume"
        )
        note_vol.setStyleSheet("color: gray; font-size: 11px;")
        vg.addWidget(self.use_npz_meta)
        vg.addWidget(self.xy_pixel)
        vg.addWidget(self.z_step)
        vg.addWidget(note_vol)
        layout.addWidget(vox_grp)
        self._toggle_spin()

        ch_grp = QGroupBox("Channel Names to Measure")
        cg = QVBoxLayout(ch_grp)
        cg.setSpacing(6)
        detect_btn = QPushButton("Auto-detect channels from TIFF")
        detect_btn.clicked.connect(self._detect_channels)
        self.ch_list = ChannelListWidget()
        note_ch = QLabel(
            "Output CSV columns:\n"
            "  cell_name | volume_voxels | volume_um3 |\n"
            "  {ch}_mean_intensity | {ch}_total_intensity"
        )
        note_ch.setStyleSheet("color: gray; font-size: 11px;")
        cg.addWidget(detect_btn)
        cg.addWidget(self.ch_list)
        cg.addWidget(note_ch)
        layout.addWidget(ch_grp)
        layout.addStretch()

    def _toggle_spin(self):
        use_meta = self.use_npz_meta.isChecked()
        self.xy_pixel.setEnabled(not use_meta)
        self.z_step.setEnabled(not use_meta)

    def _detect_channels(self):
        path = self.image_path.path
        if not path:
            QMessageBox.warning(self, "No image",
                                "Please select the hyperstack TIFF first.")
            return
        try:
            n = get_channel_count(path)
            self.ch_list.set_names([f"ch{i+1}" for i in range(n)])
            QMessageBox.information(self, "Channels detected",
                f"Found {n} channel(s). Rename them as needed.")
        except Exception as exc:
            QMessageBox.critical(self, "Error reading TIFF", str(exc))

    def validate(self) -> str | None:
        if not self.mask_folder.path:
            return "Step 4: mask folder is required."
        if not self.image_path.path:
            return "Step 4: hyperstack TIFF is required."
        if not self.output_csv.path:
            return "Step 4: output CSV path is required."
        if not self.ch_list.names:
            return "Step 4: add at least one channel name."
        return None

    def get_kwargs(self) -> dict:
        use_meta = self.use_npz_meta.isChecked()
        return {
            "mask_folder"  : self.mask_folder.path,
            "image_path"   : self.image_path.path,
            "output_csv"   : self.output_csv.path,
            "channel_names": self.ch_list.names,
            "xy_pixel_um"  : None if use_meta else self.xy_pixel.value,
            "z_step_um"    : None if use_meta else self.z_step.value,
        }


# ═══════════════════════════════════════════════════════════════════════════ #
#  Worker thread                                                              #
# ═══════════════════════════════════════════════════════════════════════════ #

class PipelineWorker(QThread):
    log_signal      = Signal(str)
    finished_signal = Signal(bool, str)

    def __init__(self, steps: list[tuple[str, Callable, dict]], parent=None):
        super().__init__(parent)
        self.steps = steps

    def _progress(self, current: int, total: int, msg: str):
        self.log_signal.emit(f"    {msg}")

    def run(self):
        for name, func, kwargs in self.steps:
            self.log_signal.emit(f"\n  {name}")
            try:
                func(**kwargs, progress_callback=self._progress)
                self.log_signal.emit(f"  {name} done.")
            except Exception:
                tb = traceback.format_exc()
                self.finished_signal.emit(False, f"{name} failed:\n{tb}")
                return
        self.finished_signal.emit(True, "All selected steps completed.")


# ═══════════════════════════════════════════════════════════════════════════ #
#  Main window                                                                #
# ═══════════════════════════════════════════════════════════════════════════ #

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Cell Microscopy Pipeline")
        self.resize(960, 760)
        self._worker = None
        self._build_ui()

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        rl = QVBoxLayout(root)
        rl.setSpacing(8)
        rl.setContentsMargins(12, 12, 12, 12)

        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)

        # Left panel
        left = QFrame()
        left.setFrameShape(QFrame.StyledPanel)
        left.setFixedWidth(200)
        ll = QVBoxLayout(left)
        ll.setSpacing(10)
        ll.addWidget(QLabel("<b>Steps to run</b>"))
        self.cb0 = QCheckBox("0 · Diagnose")
        self.cb1 = QCheckBox("1 · Combine PLYs")
        self.cb2 = QCheckBox("2 · Voxelise Cells")
        self.cb3 = QCheckBox("3 · Extract TIFs")
        self.cb4 = QCheckBox("4 · Measure")
        self.cb0.setChecked(False)   # off by default — run on demand
        for cb in (self.cb1, self.cb2, self.cb3, self.cb4):
            cb.setChecked(True)
        for cb in (self.cb0, self.cb1, self.cb2, self.cb3, self.cb4):
            ll.addWidget(cb)
        ll.addStretch()
        self.run_btn     = QPushButton("Run Selected")
        self.run_all_btn = QPushButton("Run All")
        self.cancel_btn  = QPushButton("Cancel")
        self.cancel_btn.setFixedHeight(30)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setStyleSheet("color: red;")
        for b in (self.run_btn, self.run_all_btn):
            b.setFixedHeight(36)
            ll.addWidget(b)
        ll.addWidget(self.cancel_btn)
        self.run_btn.clicked.connect(self._on_run)
        self.run_all_btn.clicked.connect(self._on_run_all)
        self.cancel_btn.clicked.connect(self._on_cancel)

        self.status_lbl = QLabel("Idle")
        self.status_lbl.setAlignment(Qt.AlignCenter)
        self.status_lbl.setStyleSheet("color: gray; font-size: 10px;")
        ll.addWidget(self.status_lbl)

        # Right: tabbed panels
        self.tabs = QTabWidget()
        self.p0 = Step0Panel()
        self.p1 = Step1Panel()
        self.p2 = Step2Panel()
        self.p3 = Step3Panel()
        self.p4 = Step4Panel()
        self.tabs.addTab(self.p0, "0 · Diagnose")
        self.tabs.addTab(self.p1, "1 · Combine PLYs")
        self.tabs.addTab(self.p2, "2 · Voxelise")
        self.tabs.addTab(self.p3, "3 · Extract TIFs")
        self.tabs.addTab(self.p4, "4 · Measure")
        split.addWidget(left)
        split.addWidget(self.tabs)
        split.setStretchFactor(1, 1)

        # Progress bar
        self.prog = QProgressBar()
        self.prog.setRange(0, 0)
        self.prog.setVisible(False)
        self.prog.setFixedHeight(6)

        # Log
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QFont("Menlo", 11))
        self.log.setMinimumHeight(180)

        log_hdr = QHBoxLayout()
        log_hdr.addWidget(QLabel("<b>Log</b>"))
        log_hdr.addStretch()
        clr = QPushButton("Clear")
        clr.setFixedWidth(60)
        clr.clicked.connect(self.log.clear)
        log_hdr.addWidget(clr)

        rl.addWidget(split, 3)
        rl.addWidget(self.prog)
        rl.addLayout(log_hdr)
        rl.addWidget(self.log, 1)

    def _log(self, msg: str):
        self.log.append(msg)
        self.log.moveCursor(QTextCursor.End)

    def _set_running(self, running: bool):
        self.run_btn.setEnabled(not running)
        self.run_all_btn.setEnabled(not running)
        self.cancel_btn.setEnabled(running)
        self.prog.setVisible(running)
        self.status_lbl.setText("⏳ Running..." if running else "✓ Idle")
        self.status_lbl.setStyleSheet(
            "color: orange; font-size: 10px; font-weight: bold;" if running
            else "color: gray; font-size: 10px;")

    def _on_cancel(self):
        if self._worker and self._worker.isRunning():
            self._log("\n  Cancelling — waiting for current cell to finish...")
            self._worker.requestInterruption()
            self._worker.quit()
            self._worker.wait(3000)   # wait up to 3 s
            self._log("  Cancelled.")
            self._set_running(False)

    def _on_run_all(self):
        for cb in (self.cb1, self.cb2, self.cb3, self.cb4):
            cb.setChecked(True)
        # Diagnose is never auto-included in Run All — must be ticked manually
        self.cb0.setChecked(False)
        self._on_run()

    def _on_run(self):
        if self._worker and self._worker.isRunning():
            QMessageBox.warning(self, "Already running",
                "A pipeline step is still running.\n"
                "Click Cancel to stop it first, or wait for it to finish.")
            return

        checks = [
            (self.cb0, "Step 0 — Diagnose",        run_diagnosis,    self.p0),
            (self.cb1, "Step 1 — Combine PLYs",    combine_plys,     self.p1),
            (self.cb2, "Step 2 — Voxelise Cells",  voxelise_cells,   self.p2),
            (self.cb3, "Step 3 — Extract TIFs",    extract_and_save, self.p3),
            (self.cb4, "Step 4 — Measure",         measure_cells,    self.p4),
        ]

        steps = []
        for idx, (cb, name, func, panel) in enumerate(checks):
            if not cb.isChecked():
                continue
            err = panel.validate()
            if err:
                QMessageBox.warning(self, "Missing input", err)
                self.tabs.setCurrentIndex(idx)
                return
            steps.append((name, func, panel.get_kwargs()))

        if not steps:
            QMessageBox.information(self, "Nothing to do",
                                    "Tick at least one step checkbox.")
            return

        self._log("─" * 60)
        step_names = "  |  ".join(n for n,_,_ in steps)
        self._log(f"Starting: {step_names}")
        self._set_running(True)

        self._worker = PipelineWorker(steps, parent=self)
        self._worker.log_signal.connect(self._log)
        self._worker.finished_signal.connect(self._on_finished)
        self._worker.start()

    @Slot(bool, str)
    def _on_finished(self, success: bool, message: str):
        self._log(f"\n{'OK' if success else 'FAILED'}  {message}")
        self._set_running(False)
        if not success:
            QMessageBox.critical(self, "Pipeline error", message)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Cell Microscopy Pipeline")
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
