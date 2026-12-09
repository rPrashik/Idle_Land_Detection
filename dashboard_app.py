"""Streamlit entry point for the geospatial workbench."""

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from idle_land_detection.local_dashboard import show_workbench

st.set_page_config(page_title="Idle Land Intelligence", layout="wide")
st.navigation([
    st.Page(lambda: show_workbench(ROOT), title="Intelligence workbench", default=True),
    st.Page("dashboard_legacy.py", title="Original workflows and monitoring"),
]).run()
