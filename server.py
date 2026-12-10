"""Run the local FastAPI backend used by the Chrome extension."""
from api import app
if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=8765, access_log=False, ws="none")

