"""
Fruit Inventory Backend
-----------------------
FastAPI + sqlite3 backend that tracks fruit stock and records the detections
sent by fruit_counter.py.

Requirements:
    pip install -r requirements.txt

Run:
    uvicorn backend:app
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import db
from api import router as dashboard_router

app = FastAPI(title="Fruit Inventory API")

# The React dashboard (Vite dev server) runs on another port
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(dashboard_router)

# Run once when the app starts
db.init_db()


class StockRequest(BaseModel):
    fruit: str
    quantity: int


class FruitRequest(BaseModel):
    # lower-case letters, digits and underscores, e.g. "dragon_fruit"
    fruit: str = Field(min_length=1, max_length=40, pattern=r"^[a-z0-9_]+$")
    min_threshold: int = Field(default=15, ge=0)


class DetectionRequest(BaseModel):
    session_id: str
    fruit: str
    track_id: int
    source: str = "unknown"


def get_fruit_row(cursor, fruit_name):
    cursor.execute("SELECT * FROM inventory WHERE fruit_name = ?", (fruit_name,))
    row = cursor.fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Fruit '{fruit_name}' not found")
    return row


# ---------------------------------------------------------
# Inventory endpoints
# ---------------------------------------------------------

@app.post("/intake")
def intake(request: StockRequest):
    """Increase a fruit's count (e.g., new stock arriving)."""
    conn = db.get_connection()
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
    conn = db.get_connection()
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


@app.post("/fruit")
def add_fruit(request: FruitRequest):
    """Make sure a fruit exists in the inventory (count 0). Safe to call repeatedly."""
    created = db.ensure_fruit(request.fruit, request.min_threshold)
    return {"fruit": request.fruit, "created": created}


@app.get("/stock")
def get_stock():
    """Return current stock levels and any low-stock alerts."""
    return db.get_stock()


# ---------------------------------------------------------
# Detections from fruit_counter.py
# ---------------------------------------------------------

@app.post("/detection")
def detection(request: DetectionRequest):
    """Record one counted fruit: adds 1 to the stock and logs the detection."""
    try:
        db.record_detection(request.session_id, request.fruit, request.track_id, request.source)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"message": f"Counted 1 {request.fruit}", "fruit": request.fruit}


@app.get("/session/counts")
def session_counts(session_id: str | None = None):
    """Per-fruit counts for one counting session, read from the database."""
    return {"session_id": session_id, "counts": db.get_session_counts(session_id)}
