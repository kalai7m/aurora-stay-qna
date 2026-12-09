# Aurora Stay Q&A

A Retrieval-Augmented Generation (RAG) system that lets AuroraStay hotel staff ask natural-language questions and receive answers grounded in the hotel's internal policy documents.

## Overview

Hotel staff frequently need to look up booking terms, cancellation policies, room configurations, and property-specific details across multiple documents. This POC replaces manual lookups with an AI assistant that retrieves relevant policy chunks and generates accurate, source-grounded answers.

## Architecture

```
User Query → Streamlit UI → Flask API → FAISS Retriever → GPT-4o-mini → Answer
```

- **Embedding model:** `BAAI/bge-m3` (1024-dim, 8192-token window) served locally
- **Vector store:** FAISS (cosine similarity, `k=8` chunks retrieved)
- **Generator:** `gpt-4o-mini` via OpenAI API
- **Evaluation judge:** `gpt-5.1` via DeepEval + GEval metrics
- **Backend:** Flask + Gunicorn (port 7860)
- **Frontend:** Streamlit (port 8501)
- **Deployment:** Docker + GitHub Codespaces

## Policy Documents

| Document | Description |
|---|---|
| `aurorastay_booking_terms_and_cancellation_policy.pdf` | Flexible, Advance Purchase, member/promo, and group rate rules; cancellation deadlines; six-property matrix |
| `aurorastay_room_types_and_configurations.pdf` | Room types, bed configurations, occupancy limits, accessible features |
| `aurorastay_payment_and_billing_policy.pdf` | Payment methods, authorisation holds, refund timelines, billing disputes |
| `aurorastay_additional_services_and_fees.pdf` | Pet fees, parking, breakfast, late checkout, crib/rollaway charges |

## Evaluation Results

Judge model: `gpt-5.1` — both sets scored with the same judge.

| Metric | Threshold | Eval set | Test set |
|---|---|---|---|
| Faithfulness | ≥ 0.85 | 0.980 ✅ | 0.960 ✅ |
| Contextual Recall | ≥ 0.80 | 0.990 ✅ | 0.980 ✅ |
| Contextual Precision | ≥ 0.75 | 0.870 ✅ | 0.880 ✅ |
| Answer Relevancy | ≥ 0.75 | 0.960 ✅ | 0.970 ✅ |
| Queries AUTO ANSWER | ≥ 50% | 100% ✅ | 100% ✅ |

## Running Locally with Docker

### Prerequisites
- Docker Desktop running
- `config.json` with `OPENAI_API_KEY`, `OPENAI_API_BASE`, and `HF_TOKEN`

### Backend
```bash
docker build \
  --build-arg HF_TOKEN=<your_hf_token> \
  -t aurora-backend \
  ./backend_files

docker run -d \
  --name aurora-backend \
  -p 7860:7860 \
  -e OPENAI_API_KEY=<your_openai_key> \
  -e OPENAI_API_BASE=https://api.openai.com/v1 \
  aurora-backend
```

### Frontend
```bash
docker build -t aurora-frontend ./frontend_files

docker run -d \
  --name aurora-frontend \
  -p 8501:8501 \
  aurora-frontend
```

Open **http://localhost:8501** in your browser.

## Project Structure

```
├── backend_files/
│   ├── app.py              # Flask API (/v1/answer, /v1/answer_with_relevant_chunks)
│   ├── rag_utils.py        # retrieve() + generate() + rag() pipeline
│   ├── faiss_index/        # Pre-built FAISS vector store
│   ├── requirements.txt
│   └── Dockerfile
├── frontend_files/
│   ├── app.py              # Streamlit UI
│   ├── requirements.txt
│   └── Dockerfile
├── Full_Code_Notebook.ipynb  # End-to-end notebook (EDA → chunking → eval → deploy)
├── config.json             # Local secrets (gitignored)
└── .gitignore
```

## Deployment on GitHub Codespaces

1. Fork / clone this repository into a Codespace
2. Add `OPENAI_API_KEY` and `OPENAI_API_BASE` as Codespace secrets
3. Build and run both Docker containers inside the Codespace
4. Set ports 7860 and 8501 to **Public** in the Ports tab
5. Use the forwarded port URL as `BACKEND_URL` in the frontend if needed
