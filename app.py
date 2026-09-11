import streamlit as st
import requests

BASE_URL = "http://127.0.0.1:8000"
st.title("Fruit Inventory Dashboard")

if st.button("Refresh"):
    st.rerun()

try:
    response = requests.get(f"{BASE_URL}/stock", timeout=2)
    data = response.json()
    stock = data["stock"]
    alerts = data["low_stock_alerts"]
except requests.exceptions.RequestException:
    st.error("Could not connect to the backend. Is it running?")
    st.stop()

cols = st.columns(len(stock))
for col, fruit in zip(cols, stock):
    col.metric(fruit["fruit"].capitalize(), fruit["count"])

for alert in alerts:
    fruit_name = alert.split(":")[1].split("(")[0].strip()
    st.warning(f"Low stock alert: Requisition required for {fruit_name}!")

st.divider()
st.subheader("Dispatch Fruit (Simulate a Sale)")

with st.form("dispatch_form"):
    fruit_choice = st.selectbox("Fruit", [item["fruit"] for item in stock])
    quantity = st.number_input("Quantity", min_value=1, value=1, step=1)
    submitted = st.form_submit_button("Dispatch")
    if submitted:
        try:
            res = requests.post(
                f"{BASE_URL}/dispatch",
                json={"fruit": fruit_choice, "quantity": quantity},
                timeout=2,
            )
            if res.status_code == 200:
                st.success(res.json()["message"])
                st.rerun()
            else:
                st.error(res.json()["detail"])
        except requests.exceptions.RequestException:
            st.error("Could not reach the backend to dispatch.")
