import os
import uvicorn
import pathlib


def main() -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    api_src = root / "apps" / "api" / "src"
    pkg_src = root / "packages"
    existing_path = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = f"{api_src};{pkg_src};{existing_path}"

    host = os.getenv("AURORA_HOST", "127.0.0.1")
    port = int(os.getenv("AURORA_PORT", "7860"))
    uvicorn.run("aurora_api.main:app", host=host, port=port, reload=True)


if __name__ == "__main__":
    main()
