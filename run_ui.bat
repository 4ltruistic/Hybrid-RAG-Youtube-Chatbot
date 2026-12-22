@echo off
title Hybrid RAG YouTube Chatbot - Streamlit Frontend
echo Starting Streamlit frontend at http://localhost:8501
python -m streamlit run frontend\streamlit_app.py --server.port 8501
pause
