import os
import psycopg2
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

DATABASE_NAME = "climbing_reports"

def generate_embedding(text):
    """Generate an embedding vector for the given text using OpenAI API."""
    client = OpenAI()
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text,
    )
    return response.data[0].embedding

def get_db_connection():
    """Create and return a database connection"""
    database_url = os.getenv('DATABASE_URL')
    if database_url:
        return psycopg2.connect(database_url, sslmode='require')
    else:
        # Local development
        return psycopg2.connect(
            host=os.getenv('DB_HOST', 'localhost'),
            port=os.getenv('DB_PORT', 5432),
            user=os.getenv('DB_USER', 'postgres'),
            password=os.getenv('DB_PASSWORD', ''),
            database=os.getenv('DB_NAME', 'climbing_reports')
        )

def search_question(query, top_k=5):
    """
    Search for climbing safety question similar to the given query
    
    Args:
        query (str): Natural language search query
        top_k (int): Number of top results to return
    
    Returns:
        list: List of dictionaries containing climbing report and analysis
    """
    # Generate embedding for the query
    query_embedding = generate_embedding(query)
    
    # Connect to database and search
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        # Use cosine similarity to find most similar chapters
        cursor.execute("""
            SELECT location, incident_type, content,
                   embedding <=> %s::vector as distance
            FROM accident_report
            ORDER BY distance
            LIMIT %s
        """, (query_embedding, top_k))
        
        results = []
        for row in cursor.fetchall():
            results.append({
                'location': row[0],
                'incident_type': row[1],
                'content': row[2],
                'similarity_score': 1 - row[3]  # Convert distance to similarity
            })
        
        return results
        
    except Exception as e:
        print(f"Error searching database: {e}")
        return []
    
    finally:
        cursor.close()
        conn.close()


