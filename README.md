# Multi-Agent Accent Detection System

Paste a **YouTube**, **Loom** or **direct media** link, or upload an audio/video file from your computer. Six cooperating
agents (orchestrated with **LangGraph**) extract the audio, transcribe it, analyse the language, classify the English
accent, challenge their own answer, and write an explainable report. **All LLM work is done by your local Llama model
through Ollama. No cloud LLM APIs are used.**

The workflow follows `docs/architecture.mermaid` exactly.

---

## 1. Tech stack

| Layer | Technology | Why |
|---|---|---|
| Frontend | **Streamlit** | Simple Python web UI, live progress, history, downloads |
| Orchestration | **LangGraph** | Multi-agent graph with conditional edges and error routing |
| LLM | **Local Llama via Ollama** (`ollama` Python client) | Private, offline-capable, structured JSON output |
| Speech-to-text | **faster-whisper** (runs locally) | Transcript + timestamps + language detection |
| Media input | **yt-dlp** (YouTube/Loom), guarded `requests` (direct links), and local file uploads | Audio/video input with size/duration limits |
| Audio processing | **ffmpeg** (bundled via `imageio-ffmpeg`) | Extract audio, convert to 16 kHz mono WAV |
| Acoustic features | **librosa** + numpy | Pitch, intonation range, speaking rate, pauses, brightness |
| Validation | **pydantic** | Every LLM reply is schema-validated, with repair retries |
| Database | **SQLite** (Python stdlib) | Run history, per-agent events, transcripts |
| Config | **python-dotenv** (`.env`) | Easy settings |
| Tests | **pytest** + Streamlit `AppTest` | 64 automated tests |

## 2. How the agents work (matches the diagram)

| Node | What it does |
|---|---|
| **1. Video Processing Agent** | Validates URL (security layer) -> downloads media -> extracts audio -> converts to 16 kHz mono WAV |
| **2. Speech-to-Text Agent** | Whisper transcript + word timestamps + language detection. Word timings inform speech-rate and pause estimates. Decision: *English?* If not, goes to the failure handler |
| **3. Linguistic Analysis Agent** | Rule-based lexical marker scan + Llama analysis of vocabulary/grammar/regional phrases. Quotes not found in the transcript are discarded (anti-hallucination) |
| **4. Accent Classification Agent** | Runs the local SpeechBrain ECAPA-TDNN checkpoint on audio and returns accent probabilities; no LLM call is used to choose the accent |
| **5. Critic / Validation Agent** | Llama provides a qualitative review and flags conflicts. Validation status is determined by the classifier score and separation from the next accent; the critic's opinion cannot override those criteria or rerun the model |
| **6. Reporting Agent** | Produces a structured, plain-language report with evidence, alternatives, limitations, and an LLM-written explanation; uses a fallback if explanation generation fails |
| **Failure handler** | Any agent failure (bad URL, download error, non-English, Ollama down, ...) -> plain-language explanation + fixes -> failure report. Partial results are kept |

**Security layer** (`services/security_service.py`): only http/https; only YouTube, Loom or direct media links; blocks
localhost, private/link-local/cloud-metadata IPs (SSRF), credentials in submitted URLs, and odd ports; re-checks each
redirect hop for direct media downloads; download size/duration caps; per-run temp folder deleted afterwards. TLS
certificate verification stays enabled; yt-dlp uses the operating system's trusted certificate store to support
enterprise HTTPS proxies. Configure the trusted CA/proxy rather than bypassing verification.

**Database:** the original diagram had no database. SQLite was **added** so you get run history and an audit trail
(`runs`, `agent_events`, `transcripts` tables in `db/schema.sql`).

**Accent model:** Agent 4 runs the local SpeechBrain ECAPA-TDNN model using the checkpoint files in `model/`. The
classifier returns cosine-similarity scores (not probabilities); these are scaled by 10 before normalization so small
similarity differences are not flattened into nearly equal scores. This improves the score distribution but is not
statistical calibration: true accuracy percentages require a labeled evaluation set. Confidence is not further
reduced by heuristic caps or LLM-generated estimates. Competing matches and their scores come only from the audio model.
The explanation and conclusion are written by the local Llama from structured findings, with instructions to avoid jargon and
unsupported claims. The report separates acoustic and linguistic evidence, conflicts, alternatives, quality limitations,
and the final conclusion. An interactive score chart shows every accent class; raw scores and model details are tucked
inside Technical Details. A complete PDF report includes the graph, transcript, and technical details.
Unvalidated or close-score results are labeled **Uncertain**. Its 16 native classes are mapped
to the app's accent categories, with unsupported labels grouped under
**Other**. The predicted accent comes from model scores on the audio, not from an LLM.

The Analyze tab accepts MP3, WAV, M4A, FLAC, OGG, OPUS, AAC, WMA, MP4, MOV, MKV, WEBM, and AVI uploads. Uploaded
files use the configured size limit, and only the first `MAX_AUDIO_SECONDS` are analyzed.

## 3. Folder structure

```
accent-detection-agent/
├── app.py                      # Streamlit UI
├── requirements.txt            # runtime dependencies
├── requirements-dev.txt        # + pytest
├── .env.example                # copy to .env
├── pytest.ini
├── agents/                     # six analysis agents
├── tools/                      # low-level media/audio/transcription/classification utilities
├── mcp_integration/            # separate MCP client and server
├── workflow/                   # LangGraph graph, pipeline, and state
├── configuration/              # settings and prompts
├── schemas/                    # structured models and agent context
├── services/                   # LLM, security, and health services
├── reporting/                  # Markdown and PDF report generation
├── storage/                    # SQLite persistence
├── resources/                  # accent definitions and linguistic lexicon
├── common/                     # exceptions, error handling, shared analysis helpers
├── accent_agent/__init__.py    # retained version metadata
├── model/                      # local ECAPA-TDNN checkpoints and hyperparameters
├── db/schema.sql               # SQLite schema
├── scripts/check_setup.py      # diagnoses your setup
├── tests/                      # 64 tests
├── docs/architecture.mermaid   # architecture diagram
├── data/                       # SQLite file + temp files are created here
└── .vscode/                    # VS Code settings + run configs
```

---

## 4. Windows + VS Code setup (step by step)

### Step 1: Install the prerequisites (one time)
1. **Python 3.11 or 3.12** from <https://www.python.org/downloads/windows/>. On the first installer screen **tick "Add python.exe to PATH"**.
2. **VS Code** from <https://code.visualstudio.com/>.
3. **Ollama for Windows** from <https://ollama.com/download> (skip if you already have it).

### Step 2: Make sure your local Llama works in Ollama
Open **PowerShell** and run:
```powershell
ollama list
```
- If you already see a Llama model (for example `llama3.1:8b`), note its **exact name**.
- If the list is empty, download one (about 4.7 GB):
```powershell
ollama pull llama3.1:8b
```
- If instead you have a Llama model as a **`.gguf` file** on your disk, register it with Ollama. Create a text file
  named `Modelfile` (no extension) containing this single line, with your real path:
  ```
  FROM C:\Models\my-llama.gguf
  ```
  then run:
  ```powershell
  ollama create my-llama -f Modelfile
  ```
  and use `my-llama` as the model name below.

Quick test (type `/bye` to leave):
```powershell
ollama run llama3.1:8b
```

### Step 3: Open the project in VS Code
1. Extract `accent-detection-agent.zip` (right-click -> *Extract All*), for example to `C:\Projects\accent-detection-agent`.
2. VS Code -> **File -> Open Folder...** -> choose the extracted `accent-detection-agent` folder.
3. If VS Code offers to install the recommended Python extension, click **Install**.
4. Open a terminal: **Terminal -> New Terminal** (it opens PowerShell in the project folder).

### Step 4: Create a virtual environment and install dependencies
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```
(Use `py -3.12` if you installed 3.12.) If PowerShell says *"running scripts is disabled"*, run this once and retry:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```
You should now see `(.venv)` at the start of the prompt. Then:
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```
This takes a few minutes (it installs Streamlit, LangGraph, Whisper, librosa, ffmpeg binary, ...).

Tell VS Code to use it: press **Ctrl+Shift+P** -> *Python: Select Interpreter* -> choose the one inside `.venv`.

### Step 5: Configure your local Llama
```powershell
copy .env.example .env
code .env
```
Edit this line to the **exact** name from `ollama list`:
```
OLLAMA_MODEL=llama3.1:8b
```
Everything else can stay as-is. (Slow PC? set `WHISPER_MODEL=tiny` and `MAX_AUDIO_SECONDS=120`. Low RAM? set `OLLAMA_NUM_CTX=4096`.)

### Step 6: Check that everything is ready
Make sure Ollama is running (the Ollama icon in the system tray, or run `ollama serve` in another terminal), then:
```powershell
python scripts/check_setup.py --chat
```
You want every line to say `[OK]` and the model to reply `ready`. If something says `[FAIL]`, see Troubleshooting below.

### Step 7: Start the app
```powershell
streamlit run app.py
```
Your browser opens at <http://localhost:8501>. Paste a video link with English speech, click **Analyze accent**, and watch the
agents work. The **first** run downloads the configured Whisper model once, which needs internet; after that it is cached.

Stop the app with **Ctrl+C** in the terminal. Next time you only need:
```powershell
.venv\Scripts\Activate.ps1
streamlit run app.py
```

### Step 8 (optional): Run the automated tests
```powershell
pip install -r requirements-dev.txt
python -m pytest -q
```

---

## 5. Using the app
- **Analyze tab:** paste a video URL or choose **Upload audio/video** to select a file -> live agent progress -> report (accent, confidence, evidence, alternatives, explanation), transcript with timestamps, agent trace, raw JSON, downloads (JSON / Markdown).
- **History tab:** every run is stored in SQLite (`data/accent_agent.db`); reopen or delete past runs.
- **Sidebar:** live system check (Ollama, model, ffmpeg, libraries, database).

Tips: pick clips of **1-5 minutes** with clear speech from **one speaker**. Very short or music-heavy clips give low confidence by design.
The report shows **Uncertain** when the available score distribution does not clearly separate a leading result.

## 6. Configuration reference
All options are in `.env.example` with comments. The important ones: `OLLAMA_MODEL`, `WHISPER_MODEL`,
`MAX_AUDIO_SECONDS`.

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `Cannot reach Ollama` | Start Ollama (tray icon / `ollama serve`). Check `OLLAMA_HOST` |
| `Model 'xyz' was not found` | `ollama list`, then set `OLLAMA_MODEL` in `.env` to an exact name from the list; restart the app |
| `.venv\Scripts\Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `pip install` fails building a package | Use Python 3.11 or 3.12 (not 3.13+ or 32-bit); upgrade pip |
| YouTube download fails / asks to sign in | `pip install -U yt-dlp`; or export browser cookies to a file and set `YTDLP_COOKIES_FILE` |
| `CERTIFICATE_VERIFY_FAILED` / local issuer certificate error | Check system date/time and configure your operating system's trusted root certificates and HTTPS proxy/firewall. yt-dlp uses the system certificate store; do not disable certificate verification. |
| `Could not load the Whisper model` | The first run needs internet. Correct proxy/TLS settings or download the model manually and set `WHISPER_MODEL` to its local folder path. |
| `WRONG_VERSION_NUMBER` or Hugging Face TLS failure | Correct the HTTPS proxy URL (including `https://` vs `http://`) or try a network that permits HTTPS to Hugging Face. The app keeps certificate checks enabled. |
| Model keeps returning invalid JSON | Use an instruction-tuned Llama 3.x (8B or larger); raise `LLM_MAX_RETRIES` |
| Very slow | `WHISPER_MODEL=tiny`, `MAX_AUDIO_SECONDS=120`, smaller Llama (`llama3.2:3b`) |
| Port 8501 busy | `streamlit run app.py --server.port 8502` |
| "Non-English speech" for English video | Whisper may mis-detect on music/noisy intros; try a cleaner clip |

## 8. Known limitations
- The accent model is trained, but its predictions can still be uncertain; see the model and confidence note in section 2.
- Only the first `MAX_AUDIO_SECONDS` of audio are analysed.
- Some YouTube videos need cookies or an updated yt-dlp. Private/members-only videos cannot be analysed.
- DNS-rebinding TOCTOU between URL validation and download is mitigated (every redirect hop is re-checked) but not eliminated for direct links.
