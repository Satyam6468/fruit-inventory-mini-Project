"""
Fruit Inventory dashboard (entry point).

    streamlit run app.py

Pages live in views/:
    counter.py     open the fruit counter, live stock, dispatch
    models.py      every model in models/ and its metrics from metrics/
    fine_tune.py   upload a dataset and fine-tune a model (saved into models/)
    evaluate.py    score models on a dataset (saved into metrics/)
"""

import streamlit as st

st.set_page_config(page_title="Fruit Inventory", page_icon="🍎", layout="wide")

navigation = st.navigation([
    st.Page("views/counter.py", title="Counter", icon="🍎", default=True),
    st.Page("views/models.py", title="Models & Metrics", icon="📊"),
    st.Page("views/fine_tune.py", title="Fine-tune", icon="🧪"),
    st.Page("views/evaluate.py", title="Evaluate", icon="✅"),
])
navigation.run()
