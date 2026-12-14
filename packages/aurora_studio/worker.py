from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

from .config import Settings
from .jobs import JobContext
from .service import Studio
from .store import valid_id


def main() -> int:
    identifier = valid_id(sys.argv[1])
    settings = Settings.default()
    directory = settings.data_dir / 'jobs' / identifier
    studio = Studio(settings, enable_queue=False)
    try:
        request = json.loads((directory / 'request.json').read_text(encoding='utf-8'))
        ctx = JobContext(studio.store, identifier, threading.Event())
        result = studio.generate_local(request, ctx)
        temp = directory / 'result.tmp'
        temp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        temp.replace(directory / 'result.json')
        return 0
    except Exception as exc:
        if isinstance(exc, OSError) and (getattr(exc, 'winerror', None) == 1455 or '1455' in str(exc)):
            message = 'Windows virtual memory is exhausted. Close large applications and retry. A system-managed page file may be needed.'
        elif 'out of memory' in str(exc).lower():
            message = 'GPU memory is full. Close other GPU applications and use the 0.6B model.'
        elif isinstance(exc, (ValueError, FileNotFoundError)):
            message = str(exc)[:400]
        else:
            message = f'{type(exc).__name__}: the neural model could not finish generation. Retry or reinstall the model.'
        # Exception type and stack locations suffice for local debugging without logging the script.
        import traceback
        locations = [{'file': Path(frame.filename).name, 'line': frame.lineno, 'function': frame.name}
                     for frame in traceback.extract_tb(exc.__traceback__)]
        (directory / 'error.json').write_text(json.dumps({'type': type(exc).__name__, 'message': message,
                                                         'locations': locations}, indent=2), encoding='utf-8')
        return 1
    finally:
        studio.models.unload()


if __name__ == '__main__':
    sys.exit(main())
