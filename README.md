# Climbing Safety RAG Assistant

A Retrieval Augmented Generation (RAG) application that provides climbing safety advice based on real incident reports.

## Local Development Setup

### Prerequisites
- Python 3.12
- PostgreSQL
- Poetry

### Database Setup
1. Create and setup the database:
```bash
python src/db_setup.py
```

2. Load climbing incident data:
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
poetry shell
```

3. Start the Gradio web interface:
```bash
python app.py
```

The app will be available at `http://localhost:7860`