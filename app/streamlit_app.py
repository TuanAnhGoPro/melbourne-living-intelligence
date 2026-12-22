"""Main entry point for the Melbourne Living Intelligence Streamlit dashboard."""

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="Melbourne Living Intelligence",
    page_icon=":material/location_city:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Shared navigation state for cross-page exploration
if "selected_compare_suburbs" not in st.session_state:
    st.session_state.selected_compare_suburbs = ["Carlton-Parkville", "Burwood-Ashburton", "Box Hill"]

pages = [
    st.Page("app_pages/overview.py", title="Overview", icon=":material/home:"),
    st.Page("app_pages/explore_suburbs.py", title="Explore suburbs", icon=":material/map:"),
    st.Page("app_pages/rental_intelligence.py", title="Rental intelligence", icon=":material/trending_up:"),
    st.Page("app_pages/suburb_clustering.py", title="Suburb clusters", icon=":material/hub:"),
    st.Page("app_pages/recommendations.py", title="Recommendations", icon=":material/tune:"),
    st.Page("app_pages/model_insights.py", title="Model insights", icon=":material/analytics:"),
]

page = st.navigation(pages, position="top")

with st.sidebar:
    st.markdown("### Melbourne Living Intelligence")
    st.caption(
        "A data science platform exploring affordability, transport access, urban amenities, "
        "and rental-market patterns across Greater Melbourne."
    )
    st.divider()
    st.markdown("**Data provenance**")
    st.caption(
        "- **Rentals:** Homes Victoria / DFFH (moving annual median, Jun 2026)\n"
        "- **Demographics:** ABS 2021 Census (SAL)\n"
        "- **Transit:** PTV / Transport Victoria stops\n"
        "- **Schools:** Dept of Education Vic (2025)"
    )
    st.divider()
    st.caption(
        "Note: Suburb-level indicators are exploratory decision-support proxies and "
        "do not replace property-level listings or financial advice."
    )

st.title(page.title, icon=page.icon)
page.run()
