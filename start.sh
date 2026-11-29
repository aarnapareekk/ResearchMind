#!/bin/bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 &
sleep 5
streamlit run User_interface/app.py \
    --server.port 7860 \
    --server.address 0.0.0.0 \
    --server.headless true
