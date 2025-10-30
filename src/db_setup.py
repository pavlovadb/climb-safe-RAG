import os
import psycopg2
from dotenv import load_dotenv

load_dotenv()

DATABASE_NAME = "climbing_reports"

conn = psycopg2.connect(
    host="localhost",
    port=5432,
    user="postgres",
    database=DATABASE_NAME
)

cur = conn.cursor()

try:
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS accident_report (
            id SERIAL PRIMARY KEY,
            location TEXT,
            incident_type TEXT,
            word_count INTEGER NOT NULL,
            content TEXT NOT NULL,
            document_source TEXT NOT NULL,
            embedding vector(1536)
        );
    """)
    conn.commit()
    print("Database setup complete!")
except Exception as e:
    print("Error during setup:", e)
finally:
    cur.close()
    conn.close()

