# Free Cloud Deployment Guide (0 Local Docker Builds Needed)

This guide deploys **NexusRAG** for **\$0 / ₹0 per month** without building heavy Docker images on your laptop:
1. **Database**: **Supabase** (Free 500 MB PostgreSQL + `pgvector`)
2. **Backend AI API**: **Hugging Face Spaces** (Free Docker Space — 16 GB RAM, 2 vCPU, built in the cloud)
3. **Frontend UI**: **Streamlit Community Cloud** (Free hosting straight from GitHub)

---

## Step 1: Set Up Supabase (`pgvector` Vector + Metadata DB)

1. Go to [supabase.com](https://supabase.com) and create a free project.
2. Open **SQL Editor → New Query** and run:
   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;
   ```
   *(All tables — `document_chunks`, `document_clearance_registry`, and `document_summaries` — are created automatically by the backend on first boot!)*
3. Click **Connect** at the top of your Supabase dashboard:
   - Choose **Session Pooler** (important: Supabase Direct Connection is IPv6-only, while **Session Pooler** on port `5432` works on IPv4 containers like Hugging Face Spaces).
   - Copy the URI, e.g.:
     ```text
     postgresql://postgres.<project-ref>:<YOUR_PASSWORD>@aws-0-<region>.pooler.supabase.com:5432/postgres?sslmode=require
     ```

---

## Step 2: Deploy the Backend on Hugging Face Spaces (16 GB RAM Free)

1. Create a free account on [huggingface.co](https://huggingface.co).
2. Click **New Space**:
   - **Space name**: `nexusrag-api`
   - **Space SDK**: **Docker** → **Blank**
   - **Hardware**: **CPU basic · 2 vCPU · 16 GB RAM · FREE**
3. Push **only** the `backend/` folder to your Space (builds on HF's cloud servers, **0 GB local Docker disk used**):
   ```powershell
   git remote add hf https://huggingface.co/spaces/<YOUR_HF_USERNAME>/nexusrag-api
   git subtree push --prefix backend hf main
   ```
   *(Because `backend/README.md` already contains `sdk: docker` and `app_port: 8000`, HF Spaces configures the port automatically.)*
4. In your HF Space → **Settings → Variables and secrets**, add:
   - **Secrets**:
     - `GEMINI_API_KEY` = your Google AI Studio key
     - `GROQ_API_KEY` = your Groq key
     - `DATABASE_URL` = your Supabase **Session Pooler** URI
     - `API_AUTH_SECRET` = any strong random string (e.g. `my-secret-token-123`)
   - **Variables**:
     - `STORAGE_BACKEND` = `supabase`
     - `ALLOWED_ORIGINS` = `https://<your-app>.streamlit.app,http://localhost:3000`
5. Once the Space status turns **Running**, verify your live API at:
   `https://<YOUR_HF_USERNAME>-nexusrag-api.hf.space/health`

---

## Step 3: Deploy the Streamlit Frontend (Streamlit Community Cloud)

1. Push your repo to **GitHub**.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**:
   - **Repository**: `<your-github-username>/rag_chatbot_multiagent`
   - **Branch**: `main`
   - **Main file path**: `frontend/streamlit/app.py`
3. Click **Advanced settings → Secrets** and add:
   ```toml
   API_BASE_URL = "https://<YOUR_HF_USERNAME>-nexusrag-api.hf.space"
   USE_API_BACKEND = "true"
   API_AUTH_SECRET = "my-secret-token-123"
   ```
4. Click **Deploy**! Within ~30 seconds your slim Streamlit frontend connects live to your Hugging Face FastAPI backend + Supabase `pgvector`.

---

## Testing Supabase Locally (Optional — Without Docker!)

You can also test the Supabase connection directly from your Python `venv` by adding to `.env`:
```env
STORAGE_BACKEND=supabase
DATABASE_URL=postgresql://postgres.<project-ref>:<YOUR_PASSWORD>@aws-0-<region>.pooler.supabase.com:5432/postgres?sslmode=require
```
And running:
```powershell
.\venv\Scripts\python -m uvicorn api.app:app --app-dir backend --port 8000
.\venv\Scripts\streamlit run frontend/streamlit/app.py
```

