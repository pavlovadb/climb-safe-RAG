import os
import psycopg2
from openai import OpenAI
from dotenv import load_dotenv
from pydantic import BaseModel
from pinecone import Pinecone

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

class ClimbingClassification(BaseModel):
    is_climbing_related: bool
    is_safety_related: bool
    confidence: float
    reasoning: str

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
    # Check if running in production (Heroku) vs development
    if os.getenv('DATABASE_URL'):
        # Production: Use Heroku PostgreSQL
        return psycopg2.connect(os.getenv('DATABASE_URL'), sslmode='require')
    else:
        # Development: Use environment variables for local database
        return psycopg2.connect(
            host=os.getenv('DB_HOST', 'localhost'),
            port=int(os.getenv('DB_PORT', 5432)),
            user=os.getenv('DB_USER', 'postgres'),
            password=os.getenv('DB_PASSWORD', ''),
            database=os.getenv('DB_NAME', 'climbing_reports')
        )

def get_pinecone_client():
    """Create and return a Pinecone client for production use"""
    api_key = os.getenv('PINECONE_API_KEY')
    if not api_key:
        raise ValueError("PINECONE_API_KEY environment variable is required")

    pc = Pinecone(api_key=api_key)
    index_name = os.getenv('PINECONE_INDEX_NAME', 'climbing-incidents')

    return pc.Index(index_name)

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

    # Check if Pinecone is configured (production)
    if os.getenv('PINECONE_API_KEY'):
        try:
            # Production: Use Pinecone
            index = get_pinecone_client()

            # Query Pinecone with namespace
            response = index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True,
                namespace="accident-report"
            )

            results = []
            for match in response['matches']:
                metadata = match.get('metadata', {})
                results.append({
                    'location': metadata.get('source', 'Unknown location'),
                    'incident_type': 'Climbing incident',
                    'content': metadata.get('text', 'No content available'),
                    'similarity_score': match['score']
                })

            return results

        except Exception as e:
            print(f"Error searching Pinecone: {e}")
            return []

    # Fallback to PostgreSQL (development or if Pinecone fails)
    conn = get_db_connection()
    cursor = conn.cursor()

    try:
        # Check if we're in production (Heroku) or development
        if os.getenv('DATABASE_URL'):
            # Production: Use Heroku schema
            cursor.execute("""
                SELECT unique_id, unique_source, metadata,
                       vector <=> %s::vector as distance
                FROM accident_report
                ORDER BY distance
                LIMIT %s
            """, (query_embedding, top_k))

            results = []
            for row in cursor.fetchall():
                metadata = row[2]
                results.append({
                    'location': metadata.get('source', 'Unknown location'),
                    'incident_type': 'Climbing incident',
                    'content': metadata.get('text', 'No content available'),
                    'similarity_score': 1 - row[3]  # Convert distance to similarity
                })
        else:
            # Development: Use local schema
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

def classify_climbing_question(question):
    """
    Classify if a question is climbing-related and safety-related using structured output.

    Args:
        question (str): The user's question

    Returns:
        ClimbingClassification: Classification with climbing and safety flags
    """
    try:
        response = client.beta.chat.completions.parse(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": """You are a classifier that determines if a question is related to climbing/mountaineering AND if it's specifically about safety.

                    Analyze the question and return:
                    - is_climbing_related: true if related to climbing/mountaineering, false otherwise
                    - is_safety_related: true if specifically about safety, accidents, or risk prevention, false otherwise
                    - confidence: float between 0-1 indicating how confident you are
                    - reasoning: brief explanation of your classification

                    Examples:
                    - "How do I belay safely?" -> climbing: true, safety: true (safety technique)
                    - "What gear do I need for ice climbing?" -> climbing: true, safety: false (general gear question)
                    - "How can I prevent climbing accidents?" -> climbing: true, safety: true (accident prevention)
                    - "What's the best climbing route in Yosemite?" -> climbing: true, safety: false (route recommendation)
                    - "How do I cook pasta?" -> climbing: false, safety: false (unrelated)
                    - "What knots are safest for climbing?" -> climbing: true, safety: true (safety-focused gear question)"""
                },
                {
                    "role": "user",
                    "content": f"Classify this question: '{question}'"
                }
            ],
            response_format=ClimbingClassification,
            max_tokens=150,
            temperature=0.1
        )

        classification = response.choices[0].message.parsed
        # print(f"Classification: climbing={classification.is_climbing_related}, safety={classification.is_safety_related} (confidence: {classification.confidence:.2f}) - {classification.reasoning}")

        return classification

    except Exception as e:
        print(f"Error in classification: {e}")
        # If classification fails, assume it's climbing and safety related to be safe
        return ClimbingClassification(
            is_climbing_related=True,
            is_safety_related=True,
            confidence=0.5,
            reasoning="Classification failed, defaulting to climbing safety"
        )

def provide_helpful_climbing_response(question):
    """
    Provide a helpful response for climbing-related but non-safety questions.
    """
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {
                    "role": "system",
                    "content": "You are stern climbing and mountaineering mentor. Provide brief, informative answers to general climbing questions. Keep responses to 2-3 sentences."
                },
                {
                    "role": "user",
                    "content": question
                }
            ],
            max_tokens=150,
            temperature=0.7
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return "I'd be happy to help with your climbing question, but I'm experiencing technical difficulties right now."

def ask_climbing_question(question, conversation_history=None):
    """
    Implement RAG to answer climbing safety questions using retrieved context.
    First classifies the question, then either provides a helpful response or uses RAG.

    Args:
        question (str): The user's question
        conversation_history (list): List of previous conversation messages for context
    """

    # Classify the question
    classification = classify_climbing_question(question)

    # If not climbing-related at all
    if not classification.is_climbing_related:
        return "I'm designed to help with climbing and mountaineering questions. Please ask me about topics like climbing techniques, gear, routes, or safety."

    # If climbing-related but not safety-related, provide helpful response
    if not classification.is_safety_related:
        return provide_helpful_climbing_response(question)

    # If both climbing and safety-related, proceed with RAG
    results = search_question(question, top_k=5)

    if not results:
        return "No results found for your query."
    
                # 'location': row[0],
                # 'incident_type': row[1],
                # 'content': row[2],
                # 'similarity_score': 1 - row[3]  # Convert distance to similarity

    # Generate LLM summary of the results
    try:
        # Prepare the results for the LLM
        results_text = ""
        for i, result in enumerate(results, 1):
            results_text += f"{i}. {result['incident_type']} in {result['location']}: {result['content']}\n"
            results_text += f"   cosine similarity score: {result['similarity_score']}\n\n"
        
        # Build conversation context if available
        conversation_context = ""
        if conversation_history:
            conversation_context = "\nConversation history:\n"
            for msg in conversation_history[-6:]:  # Last 6 messages for context
                role = "User" if msg["role"] == "user" else "Assistant"
                conversation_context += f"{role}: {msg['content']}\n"
            conversation_context += "\n"

        # Create prompt for the LLM
        prompt = f"""
        {conversation_context}Current question: "{question}"

        Here are the most relevant incident reports and analysis in North America found and their cosine similarity score:

        {results_text}

        Please provide a helpful, conversational response that incorporates the relevant reports and analysis within the conversation. You should:
        1. Answer the question briefly and informatively, based on facts from the incident report
        2. Cite a climbing incident report include details and locations if available
        3. Try to scare the user in a healthy way
        4. Do not share personal information like names

        Keep the response informative, and limit yourself to 2 to 3 paragraphs.
        """
        
        # Get LLM response
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "developer", "content": "You are a stern climbing mentor who gives safety tips to climbers and mountaineers of all experience levels."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=200,
            temperature=0.7
        )
        
        llm_summary = response.choices[0].message.content.strip()
        
        return llm_summary
    
    except Exception as e:
        print(f"Error in RAG: {e}")
        raise e 
