"""Start Alat's voice assistant.

    python run_alat.py                 # http://127.0.0.1:7870/
    python run_alat.py --port 8000

The call page is at /, the dashboard at /dashboard. Browsers allow the
microphone on localhost and on https only.
"""

from __future__ import annotations

import argparse

import uvicorn

from alat import config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default=config.HOST)
    parser.add_argument("--port", type=int, default=config.PORT)
    args = parser.parse_args()
    # Proxy headers off: the dashboard's "this computer only" rule reads the
    # real peer address, and a forwarded one is anyone's to write.
    uvicorn.run("alat.server:app", host=args.host, port=args.port, log_level="warning",
                proxy_headers=False, ws_max_size=4 * 1024 * 1024)


if __name__ == "__main__":
    main()
