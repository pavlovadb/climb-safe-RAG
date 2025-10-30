from rag import ask_climbing_question
from arize.otel import register

tracer_provider = register(
    space_id = "U3BhY2U6Mjg0MTA6UFlucg==", # in app space settings page
    api_key = "ak-4b524607-f014-41c0-a572-5e3b5d3a844e-oN26_U2o-9H0Jsthk0t4lP7xaLUzg4EB", # in app space settings page
    project_name = "climbing-app", # name this to whatever you would like
)

import os
# OPENAI_API_KEY should be set as environment variable

from openinference.instrumentation.openai import OpenAIInstrumentor
OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)

def display_result(result, question):
    print()
    print(f"You asked: {question}")
    print(f"ScareUSr8: {result}")
    print("=" * 100)

def main():
    """
    Run climbing safety questions through the RAG system with conversation history.

    Example questions:
    - "I am sport climbing for the first time. What safety tips do you have?"
    - "Do beginners tend to have more accidents than experts?"
    - "What are common mistakes with carabiners?"
    - "What is the biggest regret people have when they are unprepared in the mountains"
    - "What kinds of climbing accidents are most likely to be fatal?"
    - "How can I make sure I am rapelling safely?"
    """

    # Track conversation history
    conversation_history = []

    while True:
        question = input("What climbing safety question do you have? (type Q to exit): ")

        if question.lower() == 'q':
            break
        
        print("thinking..")

        # Add user question to conversation history
        conversation_history.append({"role": "user", "content": question})

        # Get answer with conversation context
        answer = ask_climbing_question(question, conversation_history)

        # Add assistant response to conversation history
        conversation_history.append({"role": "assistant", "content": answer})

        display_result(answer, question)


if __name__ == "__main__":
    main()