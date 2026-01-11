#!/bin/bash
# Launch Streamlit UI for APW-DTE

cd "$(dirname "$0")/.."
streamlit run src/apw_dte/ui/app.py
