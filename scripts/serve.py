"""Start the demo: python scripts/serve.py  -> http://127.0.0.1:8000
(Indexes load in the background at startup; the first search may take ~30 s.)"""
import uvicorn

from totsearch.app.server import create_app

if __name__ == "__main__":
    uvicorn.run(create_app(), host="127.0.0.1", port=8000)
