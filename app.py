"""Start the CN / MCI / AD demonstration: python app.py"""

import argparse
import sys
import webbrowser

import uvicorn

from webapp.backend.main import SITE, app

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open", action="store_true", help="open the page in a browser")
    args = parser.parse_args()
    port = args.port
    if not SITE.exists():
        sys.exit("The site has not been built. Run:\n"
                 "  cd webapp/frontend && npm install && npm run build")

    class Server(uvicorn.Server):
        async def startup(self, sockets=None):
            print("Loading models...", flush=True)
            await super().startup(sockets)
            if self.started:
                print(f"Ready: open http://127.0.0.1:{port} (Ctrl+C to stop)", flush=True)
                if args.open:
                    webbrowser.open(f"http://127.0.0.1:{port}")

    # Localhost only: not reachable from the network.
    Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")).run()
