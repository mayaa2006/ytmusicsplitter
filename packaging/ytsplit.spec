# PyInstaller spec for the ytsplit desktop app.
#   pyinstaller --noconfirm packaging/ytsplit.spec
# Produces dist/ytsplit/ytsplit.exe (one-folder build: it starts fast, and the CUDA
# libraries are far too big for a one-file exe).
#
# ffmpeg and deno are bundled if found in packaging/bin/ (the build scripts download them).
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules, copy_metadata

HERE = Path(SPECPATH)
ROOT = HERE.parent

datas, binaries, hiddenimports = [], [], []

# Packages whose data files (model lists, yaml configs, JS solvers, ...) must ship with the app.
for pkg in ("audio_separator", "yt_dlp_ejs", "clearvoice", "onnx2torch", "rotary_embedding_torch",
            "librosa", "lazy_loader", "_soundfile_data", "julius", "diffq", "einops", "beartype", "ml_collections"):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception as e:  # optional packages may be missing
        print(f"[spec] skipping {pkg}: {e}")

hiddenimports += collect_submodules("yt_dlp")
hiddenimports += collect_submodules("ytsplit")
datas += collect_data_files("ytsplit")

# Some libraries read their own version via importlib.metadata at runtime.
for dist in ("audio-separator", "yt-dlp", "torch", "tqdm", "numpy", "requests", "onnxruntime",
             "onnxruntime-gpu", "librosa", "huggingface-hub", "safetensors", "transformers", "tokenizers"):
    try:
        datas += copy_metadata(dist)
    except Exception:
        pass

# Bundled command-line tools.
bin_dir = HERE / "bin"
for exe in ("ffmpeg", "ffprobe", "deno"):
    for name in (exe + ".exe", exe):
        p = bin_dir / name
        if p.exists():
            binaries.append((str(p), "bin"))
            break

a = Analysis(
    [str(HERE / "ytsplit_gui.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "matplotlib", "IPython", "jupyter", "notebook", "pytest", "tensorboard"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ytsplit",
    icon=str(HERE / "ytsplit.ico"),
    console=False,  # windowed app; logs go to %LOCALAPPDATA%\ytsplit\ytsplit.log
    disable_windowed_traceback=False,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="ytsplit", upx=False)
