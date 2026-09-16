# Clinic Voice Intake Agent

A real-time voice AI agent that answers phone calls for a clinic, understands caller intent, books/reschedules appointments, answers policy questions using RAG, and escalates to a human when needed — all over a live phone call.

## Try it live

Call **+1 (951) 709-2247** to talk to the deployed agent.

## Features

- **Real phone calls** via Twilio (Media Streams)
- **Live speech-to-text** via Deepgram (streaming, low-latency)
- **Intent classification** (booking, reschedule, question, goodbye, unknown) via Claude with structured output
- **Appointment booking & rescheduling** with real calendar-availability checks (mocked)
- **RAG-grounded Q&A** over clinic policy docs (FAISS + local HuggingFace embeddings), so answers are grounded in real policy text instead of hallucinated
- **Confidence + streak-based escalation** to a human when the agent is repeatedly unsure
- **Natural voice output** via Deepgram TTS, streamed back in real time
- **Barge-in / interruption handling** — caller can talk over the agent and it stops immediately
- **Graceful call ending** on a detected goodbye, instead of looping

## Architecture

```
Caller's phone
     │
     ▼
  Twilio (buys number, handles telephony, Media Streams)
     │  WebSocket: raw audio in/out
     ▼
FastAPI server (app/voice/server.py)
     │
     ├─ Deepgram STT — live transcription
     ├─ LangGraph agent (app/graph/) — intent, booking, RAG, escalation
     └─ Deepgram TTS — spoken response, streamed back to Twilio
```

The core conversational logic (`app/graph/`) is transport-agnostic — the same graph runs whether input comes from a terminal (`build_graph.py`'s `run_call_loop()`) or a live phone call (`app/voice/server.py`), only the input/output layer changes.

## Project structure

```
app/
├── graph/
│   ├── state.py                  # shared conversation state (AgentState)
│   ├── nodes_greet.py            # greeting node
│   ├── nodes_intent.py           # intent classification (structured output)
│   ├── nodes_intent_router.py    # routes by classified intent
│   ├── nodes_start_router.py     # routes by current_flow (mid-flow continuation)
│   ├── nodes_extract.py          # relative date resolution ("next Monday" etc.)
│   ├── nodes_escalation.py       # confidence/streak-based escalation logic
│   ├── nodes_handlers.py         # booking, reschedule, question, goodbye, escalation, unknown handlers
│   └── build_graph.py            # wires the graph together + terminal test loop
├── rag/
│   ├── docs/                     # mock clinic policy documents
│   ├── build_index.py            # builds the FAISS vector index from docs/
│   └── retriever.py              # loads index, retrieves relevant chunks
├── tools/
│   └── calendar_tool.py          # mock calendar (check_availability, book_slot)
└── voice/
    └── server.py                 # FastAPI + WebSocket server for live phone calls

.env                               # API keys (not committed)
```

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Environment variables
Create a `.env` file in the project root:
```
ANTHROPIC_API_KEY=your_key_here
DEEPGRAM_API_KEY=your_key_here
TWILIO_ACCOUNT_SID=your_sid_here
TWILIO_AUTH_TOKEN=your_token_here
```

### 3. Build the RAG index
```bash
python3 -m app.rag.build_index
```

### 4. Test in the terminal (no phone call needed)
```bash
python3 -m app.graph.build_graph
```

### 5. Run a real phone call (local development)
```bash
# Terminal 1
python -m uvicorn app.voice.server:app --reload --port 8000

# Terminal 2
ngrok http 8000
```
Then point your Twilio number's **Voice webhook** (A call comes in) at:
```
https://YOUR-NGROK-URL.ngrok-free.dev/incoming-call
```
Call your Twilio number from a verified caller ID (required on Twilio trial accounts).

## Deployment

The live version runs on [Railway](https://railway.app) as an always-on web service (`Procfile` runs `uvicorn app.voice.server:app --host 0.0.0.0 --port $PORT`). Environment variables (`ANTHROPIC_API_KEY`, `DEEPGRAM_API_KEY`, `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`) are set as Railway secrets rather than committed. The Twilio Voice webhook points at the Railway URL's `/incoming-call` endpoint instead of an ngrok tunnel.

## How a call flows through the system

1. Caller dials the Twilio number → Twilio POSTs to `/incoming-call`, which returns TwiML instructing Twilio to open a Media Stream WebSocket to `/media-stream`
2. Twilio streams raw mulaw/8kHz audio continuously over that WebSocket
3. Audio is decoded and forwarded to Deepgram's live transcription API
4. Deepgram emits partial transcripts as the caller speaks, and buffers finalized fragments until it detects the caller has fully finished a thought (`UtteranceEnd`)
5. The complete utterance is run through the LangGraph agent (`app_graph.invoke`), which classifies intent and produces a response using the appropriate handler (booking, reschedule, RAG-grounded question answering, escalation, or goodbye)
6. The response text is converted to speech and streamed back to Twilio in small, paced chunks
7. If the caller starts speaking while the agent is still talking, playback is cancelled immediately and Twilio is told to clear its buffer (barge-in)
8. If the caller's intent is classified as `goodbye`, the agent speaks a farewell and the WebSocket is closed once playback finishes, ending the call

## Known limitations / not yet done

- Calendar and identity verification are mocked, not connected to a real system
- No persistent logging (currently `print()` statements)
- No automated tests yet
- Deployed on Railway (see [Try it live](#try-it-live)); the server runs as an always-on web service, no local machine or ngrok tunnel required
- Twilio trial account restrictions apply (verified caller IDs only, watermark on some features)

## Tech stack

LangGraph · Claude (Anthropic) · Deepgram (STT + TTS) · Twilio (Media Streams) · FastAPI · FAISS · HuggingFace sentence-transformers
