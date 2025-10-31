import gradio as gr
import os
from src.rag import ask_climbing_question
from arize.otel import register

# Set up tracing
tracer_provider = register(
    space_id="U3BhY2U6Mjg0MTA6UFlucg==",
    api_key="ak-4b524607-f014-41c0-a572-5e3b5d3a844e-oN26_U2o-9H0Jsthk0t4lP7xaLUzg4EB",
    project_name="climbing-app",
)

from openinference.instrumentation.openai import OpenAIInstrumentor
OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)

# Track conversation history globally
conversation_history = []

def chat_with_climbing_assistant(message, history):
    """
    Handle chat interaction with the climbing safety assistant.

    Args:
        message: Current user message
        history: Gradio chat history format

    Returns:
        Updated history and empty message box
    """
    global conversation_history

    # Add user message to conversation history
    conversation_history.append({"role": "user", "content": message})

    try:
        # Import here to avoid circular imports
        from src.rag import classify_climbing_question

        # First classify to determine loading message
        classification = classify_climbing_question(message)

        if classification.is_climbing_related and classification.is_safety_related:
            # Show "retrieving relevant info" for database queries
            yield "🔍 Retrieving relevant incident reports..."
        else:
            # Show "using model training set" for general responses
            yield "🤖 Using model training set..."

        # Get response from RAG system
        response = ask_climbing_question(message, conversation_history)

        # Add assistant response to conversation history
        conversation_history.append({"role": "assistant", "content": response})

        yield response

    except Exception as e:
        error_msg = f"Sorry, I encountered an error: {str(e)}"
        conversation_history.append({"role": "assistant", "content": error_msg})
        yield error_msg

# Create Gradio interface
with gr.Blocks(title="🧗 Climbing Safety Assistant") as demo:
    gr.Markdown("# 🧗 Climbing Safety Assistant")
    gr.Markdown("Ask me about climbing safety, accidents, techniques, and risk prevention!")

    chatbot = gr.ChatInterface(
        chat_with_climbing_assistant,
        examples=[
            "I am sport climbing for the first time. What safety tips do you have?",
            "Do beginners tend to have more accidents than experts?",
            "What are common mistakes with carabiners?",
            "What is the biggest regret people have when they are unprepared in the mountains?",
            "What kinds of climbing accidents are most likely to be fatal?",
            "How can I make sure I am rappelling safely?"
        ],
        title="Climbing Safety Chat",
        description="Get safety advice based on real climbing incident reports"
    )

if __name__ == "__main__":
    # For local development and Heroku deployment
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)