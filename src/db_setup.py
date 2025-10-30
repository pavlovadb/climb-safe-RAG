import os
import psycopg2
from dotenv import load_dotenv

load_dotenv()

# Use DATABASE_URL for Heroku, fallback to local config
database_url = os.getenv('DATABASE_URL')
if database_url:
    conn = psycopg2.connect(database_url, sslmode='require')
else:
    # Local development
    DATABASE_NAME = "climbing_reports"
    conn = psycopg2.connect(
        host=os.getenv('DB_HOST', 'localhost'),
        port=os.getenv('DB_PORT', 5432),
        user=os.getenv('DB_USER', 'postgres'),
        password=os.getenv('DB_PASSWORD', ''),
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

