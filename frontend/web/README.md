# Future React / Next.js Frontend

Drop your Next.js App Router project here when ready to replace or run alongside Streamlit.

1. Generate typed API contracts from the FastAPI backend:
   ```bash
   npx openapi-typescript http://localhost:8000/openapi.json -o src/types/api.ts
   ```
2. Stream responses from `POST /api/v1/chat/stream` (`event: token`, `event: metadata`, `event: done`).
3. Enable `ui-nextjs` in `../../docker-compose.yml`.

