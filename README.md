# Aurora Voice Lab

Aurora Voice Lab is a local voice production studio for Windows. It helps creators organize authorized recordings, prepare datasets, generate speech and resume interrupted work. The Python backend serves a browser interface on the local machine.

**[Windows setup](INSTALL_WINDOWS.md) · [한국어 사용 안내](docs/PROJECT_GUIDE.md) · [Privacy](PRIVACY.md) · [Model notes](MODELS.md)**

## What you can do

- Organize recordings by project and keep track of permitted uses.
- Prepare audio segments and track dataset versions across training runs.
- Generate speech with Qwen and optionally run voice conversion with Seed-VC.
- Check available memory and disk space before resource-intensive work.

Use only recordings and voices you have permission to process for the intended purpose. Keep the service on loopback. Never attach private audio or trained voice profiles to public issues.

## Run from source

This snapshot contains source and a built web interface. It excludes personal recordings, pretrained weights, virtual environments and the Windows executable. Start with the **Source reproduction** section of [INSTALL_WINDOWS.md](INSTALL_WINDOWS.md) using Python 3.12 and uv. Initial setup requires network access and substantial disk space. For the optional Seed-VC assets, review [the pinned source](third_party/seed-vc/AURORA_SOURCE.json) and run `python scripts/download_seed.py` in a clean checkout before making local changes to that dependency.

After installing the studio dependencies and required models, run from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe scripts/start_studio.py
```

## Verify a change

With the studio development environment installed, run the resource checks first, then the full Python suite.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_resources.py
.\.venv\Scripts\python.exe -m pytest -q tests
```

On 2026-12-14 the Python suite passed 80 tests with two dependency deprecation warnings on Windows with Python 3.12.14. This local result covers automated checks only. A fresh installation and full GPU inference still need separate verification.

## Contributing

Include reproduction steps, expected behavior and a regression test. Use synthetic audio fixtures. See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## License

Aurora application code is distributed under [GPL-3.0-or-later](LICENSE). Third-party components retain their respective licenses. See [third-party notices](LICENSES.md) and [dependency licenses](docs/licenses). Model and recording rights are separate.
