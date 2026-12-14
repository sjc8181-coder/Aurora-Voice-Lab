# Linux source notes (not validated)

The delivered executable and automatic installer target Windows only. Linux installation, desktop packaging, audio devices and training have not been tested. Do not interpret these notes as Linux support certification.

The Python API uses standard paths and the conversion adapter looks for `.venv-vc/bin/python` outside Windows. Use CPython 3.12, a suitable PyTorch 2.8.0 CUDA build for your hardware, and review the pinned package versions in the two Windows-tested lockfiles. Platform-specific dependency resolution may need adjustment. Build the React assets with the target-platform esbuild binary, install Qwen models using `scripts/install_models.py`, and launch `python scripts/start_studio.py`. The API binds to loopback only.

The Tk/PyInstaller desktop bootstrap uses Windows file locking and paths; use the API launcher instead. Linux, macOS, CPU training and real-time device routing are explicitly outside this release's verified scope.