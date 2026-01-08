import os
from openai import OpenAI
import psycopg2
from dotenv import load_dotenv
from chunking import chunk_climbing_accident_report

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def load_chunk_data():
    """Loads chunks, an array of dictionaries with properties:
        "location": location,
        "incident_type": incident_type,
        "word_count": len(content.split()),
        "content": content,
        "document_source": document_source
    """

    file_path = "climbing_report_2024.md"
    return chunk_climbing_accident_report(file_path)

def generate_embeddings(batch_size=100):
    # Connect to Postgres
    conn = psycopg2.connect(
        host="localhost",
        port=5432,
        user="postgres",
        database="climbing_reports"
    )
    cursor = conn.cursor()

    try:
        chunks = load_chunk_data()
        
        # Process chunks in batches
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            
            # Prepare batch data
            batch_contents = []
            batch_metadata = []
            
            for chunk in batch:
                batch_contents.append(chunk["content"])
                batch_metadata.append({
                    'location': chunk['location'],
                    'incident_type': chunk['incident_type'],
                    'word_count': chunk['word_count'],
                    'document_source': chunk['document_source'],
                    'content': chunk["content"]
                })
            
            # Create embeddings for the entire batch
            response = client.embeddings.create(
                model="text-embedding-3-small",
                input=batch_contents
            )
            
            # Store each embedding with its metadata
            for j, embedding_data in enumerate(response.data):
                metadata = batch_metadata[j]
                embedding = embedding_data.embedding
                
                # Database schema:
                # id SERIAL PRIMARY KEY,
                # location TEXT,
                # incident_type TEXT,
                # word_count INTEGER NOT NULL,
                # content TEXT NOT NULL,
                # document_source TEXT NOT NULL,
                # embedding vector(1536)

                cursor.execute(
                    """INSERT INTO accident_report
                       (location, incident_type, word_count, document_source, content, embedding)
                       VALUES (%s, %s, %s, %s, %s, %s)""",
                    (metadata['location'], metadata['incident_type'], metadata['word_count'],
                     metadata['document_source'], metadata['content'], embedding)
                )
                print(f"Stored embedding for: {metadata['content'][:50]}...")
            
            print(f"Processed batch {i//batch_size + 1}/{(len(chunks) + batch_size - 1)//batch_size}")

        conn.commit()
        print("All embeddings stored successfully!")

    except Exception as e:
        print("Error generating embeddings:", e)

    finally:
        cursor.close()
        conn.close()

if __name__ == "__main__":
    generate_embeddings()

