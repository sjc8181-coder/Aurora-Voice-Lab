# Windows installation and source build

## End user

Run AuroraVoiceLab.exe from the extracted Windows ZIP. The launcher downloads an isolated CPython 3.12 runtime, installs locked dependencies, downloads two default Qwen 0.6B models and starts a loopback web studio. Allow at least 20 GB free disk space and first-run internet. No administrator privileges or API key are required. The prepared local release already has its runtimes/models beside the EXE. Do not move only its runtime directory; virtual environments use installation-specific paths.

## Source reproduction

Install CPython 3.12 and uv. Run from the source root in PowerShell:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe --no-deps -r requirements-studio.lock
uv venv --python 3.12 .venv-vc
uv pip install --python .venv-vc/Scripts/python.exe torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-vc/Scripts/python.exe --no-deps -r requirements-conversion.lock
.venv/Scripts/python.exe scripts/install_models.py qwen-custom qwen-base
.venv/Scripts/python.exe scripts/start_studio.py
```

The web build is included. To rebuild, install the pinned web packages from `apps/web/pnpm-lock.yaml`, run `node node_modules/typescript/bin/tsc --noEmit`, then `node build.mjs` in `apps/web`. esbuild's native binary must be installed for the target OS. No frontend dev server is required at runtime.

To build the executable use a Windows CPython with Tk, PyInstaller 6.22.2, Pillow 11.3.0 and uv 0.12.13. Run `python scripts/build_desktop.py --uv PATH_TO_UV_EXE`. `--prepare` additionally builds local runtimes and copies locally available models/demo data. The original workspace layout is `WORKSPACE/work/aurora-voice-lab`; output goes to `WORKSPACE/outputs`. This build script is Windows-specific and does not sign the executable.