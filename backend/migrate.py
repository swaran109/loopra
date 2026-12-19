import json
import sqlite3
import os

db = "data/loopra.db"
js = "data/profiles.json"

os.makedirs("data", exist_ok=True)
con = sqlite3.connect(db)
cur = con.cursor()

cur.execute("""
    CREATE TABLE IF NOT EXISTS profiles (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE NOT NULL,
        industry TEXT NOT NULL,
        city TEXT NOT NULL,
        offer TEXT NOT NULL,
        need TEXT NOT NULL,
        phone TEXT DEFAULT ''
    )
""")

data = json.load(open(js, encoding="utf-8")) if os.path.exists(js) else []

for p in data:
    cur.execute(
        "INSERT OR IGNORE INTO profiles (name, industry, city, offer, need, phone) VALUES (?, ?, ?, ?, ?, ?)",
        (
            p.get("name", ""),
            p.get("industry", ""),
            p.get("city", ""),
            p.get("offer", ""),
            p.get("need", ""),
            p.get("phone", ""),
        ),
    )

con.commit()
count = cur.execute("SELECT COUNT(*) FROM profiles").fetchone()[0]
print("Migrated total profiles:", count)
con.close()