"""Entry point. Run: python main.py"""
import uvicorn
import os
from config import HOST, PORT

if __name__ == '__main__':
    os.makedirs('data', exist_ok=True)
    uvicorn.run('api.app:app', host=HOST, port=PORT, reload=False)
