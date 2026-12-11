"""Streamlit entry point and page routing.

Run with: streamlit run application.py
"""

import os
import sys

from streamlit import Page, navigation, set_page_config

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# PySpark workers run the same interpreter as the driver.
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

set_page_config(layout="wide")

navigation(
    [
        Page("app/main_view.py", title="Dashboard"),
        Page("app/roi_finder.py", title="Screener"),
        Page("app/insights.py", title="Insights"),
        Page("app/forecast.py", title="Price forecast"),
        Page("app/risk_forecast.py", title="Market risk"),
    ]
).run()
