# ClimbSafe

A Retrieval Augmented Generation (RAG) application that provides climbing safety advice based on real incident reports.

Using Gradio framework for a demo-able UI and web server functionality.

## Local Development Setup

### Prerequisites
- Python 3.13
- PostgreSQL
- Poetry

### Setting Up 
1. Make sure you have a `.env` file with with the contents of `.env.example`


### Database Setup & Data Processing
1. Create and setup the database:
```bash
python src/db_setup.py
```

2. Add your own climbing incident report to the `data_processing` directory:
   - File should be named `climbing_report_2024.md` (or `.pdf`)
   - Contains climbing accident/incident data for the RAG system to learn from
   - This file is gitignored to keep copyrighted materials private

3. Load climbing incident data:
```bash
cd data_processing
python load_embeddings.py
cd ..
```

### Running the App
1. Install dependencies:
```bash
poetry install
```

2. Activate the environment:
```bash
eval $(poetry env activate)
```

3. Start the Gradio web interface:
```bash
python app.py
```

The app will be available at `http://localhost:7860`

### CLI Usage
Alternatively, run the command-line interface:
```bash
python src/main.py
```

## Observability & Tracing

This application uses [Arize Phoenix](https://phoenix.arize.com/) for observability and tracing of LLM interactions. Both the CLI and web interfaces are instrumented to automatically trace:

- OpenAI API calls and responses
- RAG pipeline operations
- Question classification and retrieval
- Model performance metrics

### Tracing Configuration

All OpenAI calls are automatically instrumented using the `openinference-instrumentation-openai` package, providing detailed traces of:
- Token usage
- Latency metrics
- Request/response payloads
- Error tracking

### Viewing Traces

Traces are sent to the configured Arize Phoenix workspace where you can:
- Monitor model performance
- Debug issues with RAG retrieval
- Track conversation flows
- Analyze usage patterns