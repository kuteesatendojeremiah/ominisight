# OmniSight

Real-time hybrid Identity Resolution & Video Analytics pipeline. Detects faces from a
live camera feed, matches them against a local FAISS vector index of enrolled users,
and falls back to the FaceCheck.ID public OSINT API — with automatic web-scraped
context enrichment — when a face is unrecognized.

## Roadmap

- [x] Phase 1 — Project scaffold, `.cursorrules`, `requirements.txt`, `.env.example`
- [x] Phase 2 — Colab notebooks (embedding training + FAISS index generation)
- [x] Phase 3 — `src/config.py` environment loader
- [x] Phase 4 — Backend engine (`pipeline/`, `services/`)
- [x] Phase 5 — Streamlit dashboard (`src/app.py`)
- [ ] Phase 6 — Deployment guide & production hardening

## Architecture

```
src/
  config.py            # Single source of truth for env vars (dataclass-based Config)
  app.py               # Streamlit dashboard — orchestration only, no business logic
  pipeline/            # Live video path — no network I/O allowed
    capture.py         # OpenCV camera/stream lifecycle, reconnect, FPS limiting
    detector.py         # RetinaFace detection + ArcFace 512-d embedding extraction
    matcher.py           # FAISS IndexIDMap(IndexFlatL2) nearest-neighbor matching
  services/            # External I/O & persistence — no OpenCV/FAISS/camera access
    database.py         # SQLite CRUD for enrolled profiles + OSINT result cache
    osint_client.py      # Async FaceCheck.ID API client (upload -> poll -> parse)
    scraper.py           # BeautifulSoup context enrichment for OSINT source URLs
notebooks/
  01_face_embedding_training.ipynb   # Colab: build embeddings.npz from data/faces/
  02_faiss_index_generation.ipynb    # Colab: build local_faiss.index + database.db
```

## Setup

1. Create a virtual environment and install dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and fill in real values (camera source, FaceCheck.ID
   API token, etc.). `.env` is never committed.

3. (Optional but recommended) Run the two Colab notebooks in `notebooks/` to enroll a
   starter set of identities in bulk. Place the generated `local_faiss.index` at
   `index/local_faiss.index` and `database.db` at `data/database.db`. You can also skip
   this and enroll identities directly from the running dashboard's sidebar.

4. Launch the dashboard:

   ```bash
   streamlit run src/app.py
   ```

## How it works

1. `pipeline.capture.CameraStream` reads frames from the configured camera/stream at a
   bounded FPS, reconnecting automatically on drop.
2. `pipeline.detector.FaceDetector` runs RetinaFace + ArcFace on each frame to produce
   512-d embeddings for every detected face.
3. `pipeline.matcher.FaissMatcher` searches the local `IndexFlatL2` for the nearest
   enrolled embedding. A match within `MATCH_DISTANCE_THRESHOLD` resolves to a
   `services.database` profile; otherwise the face is "Unknown".
4. Unknown faces are dispatched to a background thread pool that calls
   `services.osint_client` (FaceCheck.ID) and `services.scraper` (context enrichment)
   without blocking the next rendered camera frame. Results are cached in SQLite so the
   same face isn't re-queried repeatedly.
5. `src/app.py` renders the live annotated feed alongside an OSINT context panel and an
   enrollment sidebar, using `st.session_state` for all UI state.
