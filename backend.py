"""
Minimal Fruit Inventory Backend
--------------------------------
A simple FastAPI + sqlite3 backend to track fruit stock.

Requirements:
    pip install fastapi uvicorn

Run:
    uvicorn backend:app --reload
"""

import sqlite3
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

DB_NAME = "inventory.db"

app = FastAPI(title="Fruit Inventory API")


# ---------------------------------------------------------
# Request body model (used for /intake and /dispatch)
# ---------------------------------------------------------

class StockRequest(BaseModel):
    fruit: str
    quantity: int


# ---------------------------------------------------------
# Database setup
# ---------------------------------------------------------

def get_connection():
    # A fresh connection per call keeps things simple and thread-safe
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS inventory (
            fruit_name TEXT PRIMARY KEY,
            count INTEGER,
            min_threshold INTEGER
        )
    """)

    # Pre-populate with starting fruits, but only if the table is empty
    cursor.execute("SELECT COUNT(*) FROM inventory")
    row_count = cursor.fetchone()[0]

    if row_count == 0:
        starting_fruits = [
            ("apple", 50, 15),
            ("banana", 50, 15),
            ("orange", 50, 15),
        ]
        cursor.executemany(
            "INSERT INTO inventory (fruit_name, count, min_threshold) VALUES (?, ?, ?)",
            starting_fruits,
        )

    conn.commit()
    conn.close()


# Run once when the app starts
init_db()


# ---------------------------------------------------------
# Helper function
# ---------------------------------------------------------

def get_fruit_row(cursor, fruit_name):
    cursor.execute("SELECT * FROM inventory WHERE fruit_name = ?", (fruit_name,))
    row = cursor.fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Fruit '{fruit_name}' not found")
    return row


# ---------------------------------------------------------
# Endpoints
# ---------------------------------------------------------

@app.post("/intake")
def intake(request: StockRequest):
    """Increase a fruit's count (e.g., new stock arriving)."""
    conn = get_connection()
    cursor = conn.cursor()

    get_fruit_row(cursor, request.fruit)  # will raise 404 if fruit doesn't exist

    cursor.execute(
        "UPDATE inventory SET count = count + ? WHERE fruit_name = ?",
        (request.quantity, request.fruit),
    )
    conn.commit()

    updated_row = get_fruit_row(cursor, request.fruit)
    conn.close()

    return {
        "message": f"Added {request.quantity} to {request.fruit}",
        "fruit": request.fruit,
        "new_count": updated_row["count"],
    }


@app.post("/dispatch")
def dispatch(request: StockRequest):
    """Decrease a fruit's count (e.g., a sale)."""
    conn = get_connection()
    cursor = conn.cursor()

    row = get_fruit_row(cursor, request.fruit)  # will raise 404 if fruit doesn't exist

    if row["count"] < request.quantity:
        conn.close()
        raise HTTPException(
            status_code=400,
            detail=f"Not enough stock for '{request.fruit}'. Current count: {row['count']}",
        )

    cursor.execute(
        "UPDATE inventory SET count = count - ? WHERE fruit_name = ?",
        (request.quantity, request.fruit),
    )
    conn.commit()

    updated_row = get_fruit_row(cursor, request.fruit)
    conn.close()

    return {
        "message": f"Dispatched {request.quantity} of {request.fruit}",
        "fruit": request.fruit,
        "new_count": updated_row["count"],
    }


@app.get("/stock")
def get_stock():
    """Return current stock levels and any low-stock alerts."""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM inventory")
    rows = cursor.fetchall()
    conn.close()

    stock_list = []
    low_stock_alerts = []

    for row in rows:
        fruit_info = {
            "fruit": row["fruit_name"],
            "count": row["count"],
            "min_threshold": row["min_threshold"],
        }
        stock_list.append(fruit_info)

        if row["count"] < row["min_threshold"]:
            low_stock_alerts.append(f"Low stock: {row['fruit_name']} ({row['count']} left)")

    return {
        "stock": stock_list,
        "low_stock_alerts": low_stock_alerts,
    }
