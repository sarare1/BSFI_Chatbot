"""
streamlit_app.py - The web app's entry point: loads settings and picks the page.

WHAT THIS FILE DOES
-------------------
Builds the chatbot's web app using Streamlit, a Python library that turns
a script into a web app. Start it with:

    streamlit run streamlit_app.py

The app has two pages, chosen with the menu at the top:
  - Customer chat   (app_pages/customer_chat.py)   : the chatbot customers use.
  - Manager console (app_pages/manager_console.py) : where managers approve
                                                     or reject support tickets.

IMPORTANT STREAMLIT IDEA: every time the user clicks something or sends a
message, Streamlit re-runs this file (and then the current page) from top
to bottom. Anything that must survive between re-runs (like the chat
history) is kept in "st.session_state", a memory box that belongs to this
browser tab.
"""

from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

from supportbot.observability import setup_telemetry

# Read private settings (such as HF_TOKEN) from the ".env" file in the project
# folder and make them available as environment variables. Values already set
# in the terminal take priority over the file.
load_dotenv()

# Switch on traces, metrics, and logs (see observability.py). This only does
# real work on the first run; later re-runs reuse the same setup.
setup_telemetry()

# Browser tab title and icon. Each page chooses its own width.
st.set_page_config(page_title="Northstar customer care", page_icon=":material/support_agent:")

page = st.navigation(
    [
        st.Page("app_pages/customer_chat.py", title="Customer chat", icon=":material/support_agent:", default=True),
        st.Page("app_pages/manager_console.py", title="Manager console", icon=":material/approval:"),
    ],
    position="top",
)
page.run()
