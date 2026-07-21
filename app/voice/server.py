from dotenv import load_dotenv
load_dotenv()

import os
import json
import base64
import asyncio
import time
from fastapi import FastAPI, WebSocket, Request
from fastapi.responses import Response
from deepgram import (
    DeepgramClient,
    LiveTranscriptionEvents,
    LiveOptions,
    SpeakOptions,
)

from app.graph.build_graph import build_graph
from app.graph.nodes_greet import greet_node

app = FastAPI()

deepgram_client = DeepgramClient(os.getenv("DEEPGRAM_API_KEY"))
app_graph = build_graph()


@app.get("/")
def health_check():
    return {"status": "voice server is running"}


@app.post("/incoming-call")
async def incoming_call(request: Request):
    ngrok_host = request.headers.get("host")
    twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Connect>
        <Stream url="wss://{ngrok_host}/media-stream" />
    </Connect>
</Response>"""
    return Response(content=twiml, media_type="application/xml")


def text_to_mulaw_audio(text: str) -> bytes:
    options = SpeakOptions(
        model="aura-asteria-en",
        encoding="mulaw",
        sample_rate=8000,
        container="none",
    )
    response = deepgram_client.speak.v("1").stream({"text": text}, options)
    return response.stream.getvalue()


async def send_audio_to_twilio(websocket, stream_sid, audio_bytes, speaking_flag):
    chunk_size = 160
    speaking_flag["active"] = True

    start_time = time.monotonic()
    chunk_duration = 0.02

    try:
        for index, i in enumerate(range(0, len(audio_bytes), chunk_size)):
            chunk = audio_bytes[i:i + chunk_size]
            payload = base64.b64encode(chunk).decode("utf-8")
            media_message = {
                "event": "media",
                "streamSid": stream_sid,
                "media": {"payload": payload},
            }
            await websocket.send_text(json.dumps(media_message))

            target_time = start_time + (index + 1) * chunk_duration
            remaining = target_time - time.monotonic()
            if remaining > 0:
                await asyncio.sleep(remaining)
    finally:
        # Runs even if this task gets cancelled partway through --
        # ensures the flag always ends up correctly False.
        speaking_flag["active"] = False


async def clear_twilio_buffer(websocket, stream_sid):
    clear_message = {"event": "clear", "streamSid": stream_sid}
    await websocket.send_text(json.dumps(clear_message))


async def speak_response(websocket, stream_sid, text, speaking_flag, audio_task_holder):
    """
    THE FIX for overlapping audio: before starting a new response,
    cancel whatever audio task is still running from a previous turn.
    This guarantees only ONE send_audio_to_twilio is ever active,
    no matter how quickly multiple graph turns fire in a row.
    """
    previous_task = audio_task_holder["task"]
    if previous_task is not None and not previous_task.done():
        previous_task.cancel()
        try:
            await previous_task
        except asyncio.CancelledError:
            pass
        await clear_twilio_buffer(websocket, stream_sid)

    audio_bytes = text_to_mulaw_audio(text)
    new_task = asyncio.create_task(
        send_audio_to_twilio(websocket, stream_sid, audio_bytes, speaking_flag)
    )
    audio_task_holder["task"] = new_task


async def end_call_after_speaking(audio_task_holder, websocket):
    """
    Waits for the farewell audio to finish playing, then closes the
    WebSocket -- this causes Twilio to end the call cleanly, since the
    <Connect><Stream> this call was relying on has ended.
    """
    task = audio_task_holder["task"]
    if task is not None:
        await task  # wait for the goodbye audio to actually finish sending
    await asyncio.sleep(0.3)  # tiny buffer so the last bit of audio actually plays out
    await websocket.close()


@app.websocket("/media-stream")
async def media_stream(websocket: WebSocket):
    await websocket.accept()
    print("✅ Twilio connected to /media-stream")

    main_event_loop = asyncio.get_event_loop()

    call_state = {
        "messages": [],
        "intent": None,
        "current_flow": None,
        "booking_day": None,
        "caller_name": None,
        "identity_verified": False,
        "confidence": 0.0,
        "failed_attempts": 0,
        "escalate": False,
        "end_call": False,   # ADDED -- was missing, needed by handle_goodbye_node's update
        "agent_response": "",
    }

    stream_sid_holder = {"value": None}
    speaking_flag = {"active": False}
    audio_task_holder = {"task": None}

    transcript_buffer = {"pieces": []}

    greet_update = greet_node(call_state)
    call_state.update(greet_update)
    print(f"AGENT: {call_state['agent_response']}")

    dg_connection = deepgram_client.listen.live.v("1")

    def run_agent_turn(transcript_text: str):
        print(f"YOU (caller): {transcript_text}")

        call_state["messages"] = call_state["messages"] + [
            {"role": "caller", "content": transcript_text}
        ]
        updated_state = app_graph.invoke(call_state)
        call_state.update(updated_state)

        print(f"[Agent understood intent = '{call_state['intent']}', "
              f"confidence = {call_state['confidence']}, "
              f"failed_attempts = {call_state['failed_attempts']}]")
        print(f"AGENT: {call_state['agent_response']}")

        asyncio.run_coroutine_threadsafe(
            speak_response(
                websocket,
                stream_sid_holder["value"],
                call_state["agent_response"],
                speaking_flag,
                audio_task_holder,
            ),
            main_event_loop,
        )

        if call_state["escalate"]:
            print("[Would transfer to human agent here]")

        # ADDED -- this block was missing entirely
        if call_state.get("end_call"):
            print("[Ending call after goodbye]")
            asyncio.run_coroutine_threadsafe(
                end_call_after_speaking(audio_task_holder, websocket),
                main_event_loop,
            )

    def on_transcript(self, result, **kwargs):
        transcript = result.channel.alternatives[0].transcript
        if not transcript or not result.is_final:
            return
        transcript_buffer["pieces"].append(transcript)

    def on_utterance_end(self, utterance_end, **kwargs):
        if not transcript_buffer["pieces"]:
            return
        full_sentence = " ".join(transcript_buffer["pieces"])
        transcript_buffer["pieces"] = []
        run_agent_turn(full_sentence)

    def on_speech_started(self, speech_started, **kwargs):
        if speaking_flag["active"]:
            print("[Barge-in] Caller started talking during agent speech")
            current_task = audio_task_holder["task"]
            if current_task is not None and not current_task.done():
                main_event_loop.call_soon_threadsafe(current_task.cancel)
            asyncio.run_coroutine_threadsafe(
                clear_twilio_buffer(websocket, stream_sid_holder["value"]),
                main_event_loop,
            )

    dg_connection.on(LiveTranscriptionEvents.Transcript, on_transcript)
    dg_connection.on(LiveTranscriptionEvents.UtteranceEnd, on_utterance_end)
    dg_connection.on(LiveTranscriptionEvents.SpeechStarted, on_speech_started)

    options = LiveOptions(
        model="nova-2",
        language="en-US",
        encoding="mulaw",
        sample_rate=8000,
        channels=1,
        punctuate=True,
        interim_results=True,
        vad_events=True,
        endpointing=300,
        utterance_end_ms=1000,
    )
    dg_connection.start(options)

    try:
        while True:
            raw_message = await websocket.receive_text()
            data = json.loads(raw_message)
            event_type = data.get("event")

            if event_type == "connected":
                print("Event: connected")

            elif event_type == "start":
                stream_sid_holder["value"] = data["start"]["streamSid"]
                print(f"Event: start — stream SID: {stream_sid_holder['value']}")
                await speak_response(
                    websocket, stream_sid_holder["value"], call_state["agent_response"],
                    speaking_flag, audio_task_holder,
                )

            elif event_type == "media":
                audio_bytes = base64.b64decode(data["media"]["payload"])
                dg_connection.send(audio_bytes)

            elif event_type == "stop":
                print("Event: stop — call ended")
                break

    except Exception as e:
        print(f"WebSocket closed or errored: {e}")

    finally:
        dg_connection.finish()