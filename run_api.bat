@echo off
title Hybrid RAG YouTube Chatbot - FastAPI Backend
echo Starting FastAPI backend at http://127.0.0.1:8000 (Swagger docs: /docs)
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
pause
