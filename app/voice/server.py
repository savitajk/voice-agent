"""
server.py

Minimal FastAPI server with a WebSocket endpoint for Twilio Media
Streams. Audio isn't processed yet -- this just confirms Twilio can
connect and logs the connected/start/media/stop events it sends.
"""

from fastapi import FastAPI, WebSocket
import json

from fastapi import Request
from fastapi.responses import Response

app = FastAPI()


@app.get("/")
def health_check():
    """Simple route to confirm the server is up at all (visit in browser)."""
    return {"status": "voice server is running"}


@app.websocket("/media-stream")
async def media_stream(websocket: WebSocket):
    await websocket.accept()
    print("✅ Twilio connected to /media-stream")

    try:
        while True:
            raw_message = await websocket.receive_text()
            data = json.loads(raw_message)

            event_type = data.get("event")

            if event_type == "connected":
                print("Event: connected")
            elif event_type == "start":
                print(f"Event: start — stream SID: {data['start']['streamSid']}")
            elif event_type == "media":
                # TODO: process audio chunks (not yet implemented)
                print("Event: media (audio chunk received)")
            elif event_type == "stop":
                print("Event: stop — call ended")
                break

    except Exception as e:
        print(f"WebSocket closed or errored: {e}")


@app.post("/incoming-call")
async def incoming_call(request: Request):
    """
    Twilio calls this via webhook when someone dials your number.
    We respond with TwiML telling Twilio to open a Media Stream
    to our WebSocket endpoint.
    """
    ngrok_host = request.headers.get("host")  # e.g. abcd1234.ngrok-free.dev

    twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Connect>
        <Stream url="wss://{ngrok_host}/media-stream" />
    </Connect>
</Response>"""

    return Response(content=twiml, media_type="application/xml")