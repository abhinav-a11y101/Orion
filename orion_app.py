"""
Orion 1.2 chat window. Opens in your browser at http://127.0.0.1:7860
Needs llama-server running (start_orion.bat does both). Works offline after the necessary models and dependencies are installed.
"""
import os
import time

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # no phoning home: stays offline
import gradio as gr

import orion_core as core
import orion_extras as ex

SKILLS = core.load_skills()

CSS = """
footer {display: none !important;}
#title h1 {margin-bottom: 0;}
"""


def _bubble(title, content="", done=False):
    return {"role": "assistant", "content": content, "metadata": {"title": title, "status": "done" if done else "pending"}}


def _say(chat_ui, text):
    chat_ui.append({"role": "assistant", "content": text})


def stream_answer(chat_ui, memory, system, model_msg, think):
    """Streams the model's reply into chat_ui. Yields chat_ui; the final answer text is in the last yield's .answer."""
    think_idx = answer_idx = None
    thinking = answer = ""
    t0 = time.time()
    if think:
        chat_ui.append(_bubble("💭 Thinking…"))
        think_idx = len(chat_ui) - 1
        yield chat_ui, answer
    for kind, piece in core.stream_reply(system, memory, model_msg, think):
        if kind == "thinking":
            if not think:
                continue                     # thinking is off: hide any stray reasoning
            thinking += piece
            meta = ({"title": "💭 Thinking…", "status": "pending"} if answer_idx is None
                    else chat_ui[think_idx]["metadata"])          # answer already started: keep "Thought for"
            chat_ui[think_idx] = {"role": "assistant", "content": thinking, "metadata": meta}
        else:
            if answer_idx is None:
                if think_idx is not None:
                    chat_ui[think_idx] = _bubble(f"💭 Thought for {time.time() - t0:.0f}s",
                                                 thinking or "(no visible reasoning)", done=True)
                chat_ui.append({"role": "assistant", "content": ""})
                answer_idx = len(chat_ui) - 1
            answer += piece
            chat_ui[answer_idx] = {"role": "assistant", "content": answer.lstrip()}
        yield chat_ui, answer
    if think_idx is not None and chat_ui[think_idx]["metadata"].get("status") == "pending":
        chat_ui[think_idx] = _bubble(f"💭 Thought for {time.time() - t0:.0f}s", thinking or "(no visible reasoning)", done=True)
    if answer_idx is None:
        _say(chat_ui, "(I ran out of room before answering. Try again, or turn thinking off.)")
    yield chat_ui, answer


def respond(msg, chat_ui, memory, think, speak_on, data_file):
    """Yields (chat_ui, memory, textbox_value, audio_reply, data_file)."""
    if isinstance(msg, str):
        msg = {"text": msg, "files": []}
    text = (msg.get("text") or "").strip()
    files = [f if isinstance(f, str) else f.get("path") for f in (msg.get("files") or [])]
    images = [f for f in files if f.lower().endswith(ex.IMAGE_EXT)]
    tables = [f for f in files if f.lower().endswith(ex.DATA_EXT)]
    clear_box = {"text": "", "files": []}
    if not text and not files:
        yield chat_ui, memory, clear_box, None, data_file
        return
    if tables:
        data_file = tables[-1]

    chat_ui = list(chat_ui)
    for f in files:
        chat_ui.append({"role": "user", "content": {"path": f}})
    if text:
        chat_ui.append({"role": "user", "content": text})
    low = text.lower()

    def done(reply_text=None, mem=None):
        audio = ex.speak(reply_text) if (speak_on and reply_text) else None
        return chat_ui, (memory if mem is None else mem), clear_box, audio, data_file

    # ---------------- built-in commands (no model needed)
    if low == "/help":
        _say(chat_ui, core.help_text(SKILLS)); yield done(); return
    if low == "/clear":
        yield [_bubble("Memory cleared", "Fresh start! 👋", done=True)], [], clear_box, None, None; return
    if low.startswith("/remember"):
        _say(chat_ui, ex.add_memory(text[9:])); yield done(); return
    if low.startswith("/forget"):
        _say(chat_ui, ex.forget_memory(text[7:])); yield done(); return
    if low.startswith("/memories"):
        _say(chat_ui, ex.list_memories()); yield done(); return

    # ---------------- /imagine (image model, not the language model)
    if low.startswith("/imagine"):
        prompt = text[8:].strip()
        if not prompt:
            _say(chat_ui, "Describe the picture after the command, like `/imagine a robot lifting weights, cartoon style`.")
            yield done(); return
        ok, why = ex.imagine_ready()
        if not ok:
            _say(chat_ui, why); yield done(); return
        chat_ui.append(_bubble("🎨 Generating your image… (time varies by hardware)"))
        yield chat_ui, memory, clear_box, None, data_file
        t0 = time.time()
        try:
            path = ex.generate_image(prompt)
            chat_ui[-1] = _bubble(f"🎨 Made in {time.time() - t0:.0f}s", f"Prompt: {prompt}", done=True)
            chat_ui.append({"role": "assistant", "content": {"path": path}})
        except Exception as e:
            chat_ui[-1] = _bubble("🎨 Image generation failed", str(e), done=True)
        mem = memory + [{"role": "user", "content": text}, {"role": "assistant", "content": f"(I generated an image of: {prompt})"}]
        yield done(mem=mem); return

    if not core.server_ok():
        _say(chat_ui, "⚠️ I can't reach my engine (llama-server). Start Orion with **start_orion.bat**, wait for it to load, then try again.")
        yield done(); return

    status = data = None
    # ---------------- photo → vision
    if images:
        if not ex.vision_available():
            _say(chat_ui, "I can't see images yet: put the vision file (mmproj) in `models\\vision` and restart Orion.")
            yield done(); return
        question = text or "Describe this image."
        system = core.system_prompt(SKILLS)
        model_msg = [{"type": "text", "text": question}] + [
            {"type": "image_url", "image_url": {"url": ex.image_data_url(p)}} for p in images]
        chat_ui.append(_bubble("👁️ Looking at your image… (can take a minute)"))
        yield chat_ui, memory, clear_box, None, data_file
        chat_ui.pop()
        mem_text = f"[sent {len(images)} image(s)] {question}"
    # ---------------- spreadsheet → /analyze (pandas)
    elif tables or low.startswith(("/analyze", "/analyse")):
        question = text[8:].strip() if low.startswith(("/analyze", "/analyse")) else text
        question = question or "Summarize this data."
        if not data_file or not os.path.exists(data_file):
            _say(chat_ui, "Attach a CSV or Excel file with the 📎 button, then ask your question.")
            yield done(); return
        data, status = ex.analyze_table(data_file, question)
        system = core.system_prompt(SKILLS, SKILLS.get("/analyze"))
        model_msg = f"{data}\n\nQuestion: {question}"
        mem_text = text or f"[attached {os.path.basename(data_file)}] {question}"
    # ---------------- everything else (normal chat, skills, /research)
    else:
        system, model_msg, status, data, skill = core.build_request(text, memory, SKILLS)
        mem_text = text

    if status:
        chat_ui.append(_bubble(f"🔎 {status}", f"```\n{data}\n```", done=True))
        yield chat_ui, memory, clear_box, None, data_file

    answer = ""
    try:
        for chat_ui, answer in stream_answer(chat_ui, memory, system, model_msg, think):
            yield chat_ui, memory, clear_box, None, data_file
    except Exception as e:
        _say(chat_ui, f"⚠️ Something went wrong talking to the engine: {e}")
        yield done(); return

    # chat memory keeps what the user said and Orion's final answer (not thinking, data blocks or images)
    mem = memory + [{"role": "user", "content": mem_text}, {"role": "assistant", "content": answer.strip()}]
    yield done(answer.strip(), mem)


def voice_in(audio_path, chat_ui, memory, think, speak_on, data_file):
    """Microphone → text (faster-whisper) → same flow as typing."""
    if not audio_path:
        yield chat_ui, memory, {"text": "", "files": []}, None, data_file, None
        return
    if not ex.stt_available():
        chat_ui = chat_ui + [{"role": "assistant", "content": "Voice input isn't installed yet: run `python -m pip install -r requirements_extras.txt`."}]
        yield chat_ui, memory, {"text": "", "files": []}, None, data_file, None
        return
    chat_ui = chat_ui + [_bubble("🎙️ Listening…")]
    yield chat_ui, memory, {"text": "", "files": []}, None, data_file, None
    try:
        text = ex.transcribe(audio_path)
    except Exception as e:
        text = ""
        chat_ui[-1] = _bubble("🎙️ Couldn't transcribe", str(e), done=True)
    else:
        chat_ui = chat_ui[:-1]
    if not text:
        yield chat_ui, memory, {"text": "", "files": []}, None, data_file, None
        return
    for out in respond({"text": text, "files": []}, chat_ui, memory, think, speak_on, data_file):
        yield (*out, None)


def clear():
    return [], [], {"text": "", "files": []}, None, None


with gr.Blocks(title="Orion 1.2") as app:
    gr.Markdown("# 🌌 Orion 1.2\nYour offline AI assistant, the successor to Nova. Type `/help` for everything Orion can do.",
                elem_id="title")
    chat = gr.Chatbot(height=540, show_label=False,
                      placeholder="**Orion 1.2 is ready.** Chat, attach a photo or spreadsheet with 📎, talk with 🎙️, or try `/imagine`, `/remember`.")
    memory = gr.State([])
    data_file = gr.State(None)
    box = gr.MultimodalTextbox(placeholder="Message Orion…  (Enter to send, 📎 to attach a photo or CSV)", show_label=False,
                               file_types=["image", ".csv", ".xlsx", ".xls", ".tsv"], file_count="multiple", autofocus=True)
    with gr.Row():
        think = gr.Checkbox(label="💭 Thinking mode (slower, better for hard questions)", value=False)
        speak_on = gr.Checkbox(label="🔊 Speak replies", value=False)
        clr = gr.Button("🗑️ Clear chat", scale=0)
    with gr.Row():
        mic = gr.Audio(sources=["microphone"], type="filepath", label="🎙️ Talk to Orion (record, then stop)")
        audio_out = gr.Audio(label="Orion's voice", autoplay=True, interactive=False)
    gr.Markdown("Skills: " + "  ".join(f"`{c}`" for c in SKILLS) + "  ·  Runs locally")

    outs = [chat, memory, box, audio_out, data_file]
    box.submit(respond, [box, chat, memory, think, speak_on, data_file], outs)
    mic.stop_recording(voice_in, [mic, chat, memory, think, speak_on, data_file], outs + [mic])
    clr.click(clear, None, outs)

if __name__ == "__main__":
    print("Opening Orion 1.2 at http://127.0.0.1:7860 ...")
    app.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True, css=CSS, allowed_paths=[ex.OUTPUT_DIR])
