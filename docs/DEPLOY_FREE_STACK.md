# Free Cloud Deployment Guide (No Credit Card, No Local Docker Build)

This guide deploys **NexusRAG** for **\$0 / ₹0 per month** with **no credit card required** and **no local Docker builds**:
1. **Database**: **Supabase** (Free 500 MB PostgreSQL + `pgvector`)
2. **Backend AI API**: **Render Free Web Service** (512 MB RAM, Lite Mode using Gemini API embeddings)
3. **Frontend UI**: **Streamlit Community Cloud** (Free hosting straight from GitHub)

---

## Step 1: Set Up Supabase (`pgvector` Vector + Metadata DB)

1. Go to [supabase.com](https://supabase.com) and create a free project.
2. Open **SQL Editor → New Query** and run:
   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;
   ```
   *(Tables `document_chunks`, `document_clearance_registry`, and `document_summaries` are created automatically on first startup.)*
3. Click **Connect** at the top of your Supabase dashboard:
   - Select **Session Pooler** (port `5432`, IPv4 compatible with Render).
   - Copy the connection URI:
     ```text
     postgresql://postgres.<project-ref>:<YOUR_PASSWORD>@aws-0-<region>.pooler.supabase.com:5432/postgres?sslmode=require
     ```

---

## Step 2: Deploy Backend on Render Free (512 MB RAM Lite Mode)

1. Create a free account at [render.com](https://render.com) (no credit card required) and connect your GitHub repository.
2. Either click **New → Blueprint** (it automatically reads [`render.yaml`](../render.yaml)) **OR** click **New → Web Service** with:
   - **Root Directory**: `backend`
   - **Runtime**: `Python 3`
   - **Build Command**: `pip install -r requirements-lite.txt`
   - **Start Command**: `uvicorn api.app:app --host 0.0.0.0 --port $PORT --workers 1`
   - **Instance Type**: **Free (512 MB RAM)**
3. Add Environment Variables in Render:
   - `STORAGE_BACKEND` = `supabase`
   - `EMBEDDING_PROVIDER` = `gemini`
   - `ENABLE_RERANKER` = `false`
   - `ENABLE_NEMO_GUARDRAILS` = `false`
   - `DATABASE_URL` = your Supabase **Session Pooler** URI
   - `GEMINI_API_KEY` = your Google AI Studio key
   - `GROQ_API_KEY` = your Groq key
   - `API_AUTH_SECRET` = any strong secret string
   - `ALLOWED_ORIGINS` = `https://<your-app>.streamlit.app,http://localhost:3000`
4. Verify your live backend at `https://<your-render-service>.onrender.com/health`.

> [!NOTE]
> Render Free spins down after 15 minutes of inactivity. The first query after sleeping takes ~30–60 seconds to wake up; `HttpBackendClient` already uses a 180s timeout to handle cold starts cleanly.

---

## Step 3: Deploy Frontend on Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**:
   - **Repository**: `<your-github-username>/NexusRAG-Supervised-Multi-Agent-RAG-Platform-`
   - **Branch**: `main`
   - **Main file path**: `frontend/streamlit/app.py`
2. Open **Advanced settings → Secrets** and add:
   ```toml
   API_BASE_URL = "https://<your-render-service>.onrender.com"
   USE_API_BACKEND = "true"
   API_AUTH_SECRET = "<same API_AUTH_SECRET set in Render>"
   ```
3. Click **Deploy**. Your Streamlit UI now connects live to Render Free + Supabase `pgvector`.
