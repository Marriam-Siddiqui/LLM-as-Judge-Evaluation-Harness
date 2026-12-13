# LLM as Judge Evaluation Harness

This project compares two retrieval approaches on the same set of questions and source material. It runs each question through a RAG pipeline, asks an LLM judge to score the answer, and shows the results in a small local dashboard.

The comparison is deliberately simple:

* Pipeline A uses local sentence embeddings and Chroma for vector similarity search.
* Pipeline B uses BM25 keyword retrieval.
* Both pipelines use the same document chunks, prompt, language model, and golden question set.

That keeps the comparison focused on retrieval instead of changing several parts of the system at once.

## What it measures

Each generated answer receives two scores from 1 to 5:

* Faithfulness checks whether the answer stays grounded in the retrieved context.
* Relevance checks whether the answer actually responds to the question.

Retrieval is scored separately:

* Context precision checks how useful the retrieved chunks are.
* Context recall checks whether the chunks contain what is needed for the reference answer.

The dashboard lets you compare average scores, search the golden question set, inspect individual answers, and expand the retrieved context behind each result.

## Project layout

```text
backend.py              FastAPI application and evaluation runner
golden_qa.py             Questions and reference answers
judge.py                 LLM based answer and retrieval scoring
pipeline_a.py            Vector similarity baseline
pipeline_b.py            BM25 keyword baseline
sample_doc.txt           Source document used by both pipelines
frontend/                React and Vite dashboard
requirements.txt         Python dependencies
```

## Technology

- Backend: Python and FastAPI
- Retrieval: Chroma, sentence-transformers, and BM25
- Model provider: Groq
- Frontend: React and Vite
- Evaluation: LLM-based answer and retrieval metrics

## Requirements

* Python 3.10 or newer
* Node.js 18 or newer
* A Groq API key

The first run of Pipeline A also downloads the embedding model used by `sentence-transformers`.

## Setup

Create and activate a virtual environment, then install the Python packages:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Install the dashboard dependencies:

```powershell
cd frontend
npm install
```

## Run it locally

Start the backend from the project root:

```powershell
uvicorn backend:app --reload --port 8000
```

In a second terminal, start the dashboard:

```powershell
cd frontend
npm run dev
```

Open the local address printed by Vite. The dashboard uses the backend at `http://localhost:8000`.

The first request can take a little longer because Pipeline A builds its local vector store and both pipelines call the language model for every golden question.

## API endpoints

* `GET /api/health` confirms that the backend is running.
* `GET /api/results` runs both pipelines and returns their answers, retrieved context, and scores.

## Notes

This is an evaluation sandbox rather than a production service. The CORS policy is open for local development, the evaluation endpoint runs the full question set on each request, and the LLM judge is intentionally strict about unsupported claims.