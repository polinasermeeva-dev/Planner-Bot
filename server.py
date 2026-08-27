"""
AI Task Planner Telegram Bot
=============================

A single-file Flask service that:
  * Receives Telegram messages via webhook (instant, 24/7 replies).
  * Uses the OpenAI API (GPT) to understand what the user wants
    (add a task, mark it done, delete it, list tasks, or just chat)
    and turns that into structured actions.
  * Stores tasks in a local JSON file (data.json) organized into the
    same 5 sections as the planner web page: urgent, today, tomorrow,
    todo, learn.
  * Runs a background scheduler that checks every minute for tasks
    whose reminder time has arrived and sends a Telegram message.
  * Exposes a small REST API (protected by a shared secret) that the
    planner HTML page polls, so the web page and the bot always show
    the same data.

Deployment: see the instructions delivered alongside this file.
"""

import os
import json
import time
import uuid
import threading
import datetime as dt
from pathlib import Path

import requests
from flask import Flask, request, jsonify, abort
from flask_cors import CORS
from apscheduler.schedulers.background import BackgroundScheduler

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None

# ---------------------------------------------------------------------------
# Configuration (all via environment variables)
# ---------------------------------------------------------------------------

BOT_TOKEN = os.environ.get("BOT_TOKEN", "")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
ADMIN_CHAT_ID = os.environ.get("ADMIN_CHAT_ID", "").strip()
API_SECRET = os.environ.get("API_SECRET", "")
WEBHOOK_SECRET = os.environ.get("WEBHOOK_SECRET", "")  # Telegram secret_token
TIMEZONE_OFFSET_HOURS = float(os.environ.get("TIMEZONE_OFFSET_HOURS", "3"))  # Europe/Moscow default

DATA_FILE = Path(os.environ.get("DATA_FILE", str(Path(__file__).parent / "data.json")))
TELEGRAM_API = f"https://api.telegram.org/bot{BOT_TOKEN}"

SECTIONS = ["urgent", "today", "tomorrow", "todo", "learn"]
SECTION_NAMES_RU = {
    "urgent": "Срочное",
    "today": "Сегодня",
    "tomorrow": "Завтра",
    "todo": "Что нужно сделать",
    "learn": "Что нужно изучить",
}

client = OpenAI(api_key=OPENAI_API_KEY) if (OpenAI and OPENAI_API_KEY) else None

app = Flask(__name__)
# The planner HTML page is opened as a local file:// page, so its requests
# to this API are cross-origin. Allow that for the /api/* routes only —
# actual protection is the X-Api-Secret header check, not CORS.
CORS(app, resources={r"/api/*": {"origins": "*"}}, allow_headers=["Content-Type", "X-Api-Secret"])
_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Data persistence
# ---------------------------------------------------------------------------

def _empty_data():
    return {s: [] for s in SECTIONS}


def load_data():
    if not DATA_FILE.exists():
        return _empty_data()
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return _empty_data()
    for s in SECTIONS:
        data.setdefault(s, [])
    return data


def save_data(data):
    tmp = DATA_FILE.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(DATA_FILE)


def new_task(text, section, due_at=None):
    return {
        "id": uuid.uuid4().hex[:12],
        "text": text,
        "done": False,
        "section": section,
        "dueAt": due_at,  # ISO 8601 string, local time, or None
        "reminded": False,
        "createdAt": dt.datetime.utcnow().isoformat() + "Z",
    }


# ---------------------------------------------------------------------------
# Telegram helpers
# ---------------------------------------------------------------------------

def tg_send(chat_id, text):
    if not BOT_TOKEN:
        return
    try:
        requests.post(
            f"{TELEGRAM_API}/sendMessage",
            json={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
            timeout=10,
        )
    except requests.RequestException as e:
        print("Telegram send error:", e)


def tg_get_file_bytes(file_id):
    resp = requests.get(f"{TELEGRAM_API}/getFile", params={"file_id": file_id}, timeout=15)
    resp.raise_for_status()
    file_path = resp.json()["result"]["file_path"]
    file_url = f"https://api.telegram.org/file/bot{BOT_TOKEN}/{file_path}"
    file_resp = requests.get(file_url, timeout=30)
    file_resp.raise_for_status()
    return file_resp.content, file_path


def transcribe_voice(file_id):
    """Download a Telegram voice/audio message and transcribe it with Whisper."""
    audio_bytes, file_path = tg_get_file_bytes(file_id)
    ext = file_path.rsplit(".", 1)[-1] if "." in file_path else "oga"
    result = client.audio.transcriptions.create(
        model="whisper-1",
        file=(f"voice.{ext}", audio_bytes),
        language="ru",
    )
    return (result.text or "").strip()


# ---------------------------------------------------------------------------
# GPT-powered message understanding
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """Ты — личный ассистент по задачам пользователя в Telegram. Пользователь пишет тебе
(иногда голосом, через распознавание речи — там возможны ошибки/опечатки транскрипции)
на русском (иногда на английском) о своих делах, а ты:
1) поддерживаешь обычный разговор, если сообщение не про задачи;
2) когда сообщение описывает дело, напоминание или задачу — извлекаешь её и вызываешь
   инструменты, чтобы записать/изменить/удалить/показать задачи в планировщике.

Разделы планировщика ровно такие (используй именно эти ключи):
- urgent — срочное
- today — на сегодня
- tomorrow — на завтра
- todo — что нужно сделать (без чёткого срока)
- learn — что нужно изучить

Если пользователь называет конкретную дату/время напоминания — переведи их в ISO 8601
(YYYY-MM-DDTHH:MM:SS) в часовом поясе пользователя (не добавляй Z и смещение),
используя текущее время, которое тебе передано в сообщении. Если срок не указан —
due_at не задавай.

Если не ясно, к какому разделу отнести задачу — выбери наиболее логичный сам, не переспрашивая
по мелочам, но кратко скажи пользователю, куда добавил.

КРИТИЧЕСКИ ВАЖНО про удаление (complete_task/delete_task):
- Вызывай delete_task ТОЛЬКО если пользователь явно и недвусмысленно попросил удалить/убрать/стереть
  конкретную задачу (например «удали задачу про звонок маме» или «убери первую из сегодняшних»).
- Просьба ДОБАВИТЬ новую задачу — это всегда только add_task. Никогда не удаляй и не трогай
  существующие задачи просто потому, что добавляется новая, даже если тема похожа.
- Если сообщение (особенно распознанное из голоса) можно понять двояко — трактуй его в пользу
  ДОБАВЛЕНИЯ, а не удаления: удаление необратимо и должно быть однозначным намерением.
- Если не уверен, какую именно задачу пользователь просит удалить — не удаляй, а переспроси в ответе.
- За одно сообщение удаляй не больше задач, чем пользователь явно перечислил.

В начале своего текстового ответа (перед описанием того, что ты сделал) кратко процитируй,
как ты понял сообщение пользователя — например: «Поняла: „позвонить в банк завтра в 15:00“.» —
это особенно важно для голосовых сообщений, чтобы пользователь видел, что распознала модель.

Всегда отвечай дружелюбно и по-человечески, как в обычном чате, а не как формальный бот.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add_task",
            "description": "Добавить новую задачу/напоминание в планировщик.",
            "parameters": {
                "type": "object",
                "properties": {
                    "section": {"type": "string", "enum": SECTIONS},
                    "text": {"type": "string", "description": "Текст задачи"},
                    "due_at": {
                        "type": "string",
                        "description": "ISO 8601 локальное время напоминания, если пользователь его назвал. Иначе не передавать поле.",
                    },
                },
                "required": ["section", "text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "complete_task",
            "description": "Отметить задачу выполненной по её id.",
            "parameters": {
                "type": "object",
                "properties": {"task_id": {"type": "string"}},
                "required": ["task_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_task",
            "description": "Удалить задачу по её id.",
            "parameters": {
                "type": "object",
                "properties": {"task_id": {"type": "string"}},
                "required": ["task_id"],
            },
        },
    },
]


def local_now():
    return dt.datetime.utcnow() + dt.timedelta(hours=TIMEZONE_OFFSET_HOURS)


def tasks_context_block(data):
    lines = []
    for s in SECTIONS:
        for t in data[s]:
            if t["done"]:
                continue
            due = f", напоминание: {t['dueAt']}" if t.get("dueAt") else ""
            lines.append(f"  id={t['id']} [{SECTION_NAMES_RU[s]}] {t['text']}{due}")
    return "\n".join(lines) if lines else "  (пока пусто)"


def handle_user_message(chat_id, text):
    if client is None:
        tg_send(chat_id, "Бот пока не настроен: не задан OPENAI_API_KEY на сервере.")
        return

    with _lock:
        data = load_data()
        context = (
            f"Текущее время пользователя: {local_now().isoformat()}\n"
            f"Текущие незавершённые задачи:\n{tasks_context_block(data)}\n\n"
            f"Сообщение пользователя: {text}"
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": context},
        ]
        actions_done = []
        reply_text = ""

        for _ in range(4):  # allow a few tool round-trips
            resp = client.chat.completions.create(
                model=OPENAI_MODEL,
                max_tokens=1024,
                tools=TOOLS,
                messages=messages,
            )

            msg = resp.choices[0].message
            tool_calls = msg.tool_calls or []
            if msg.content:
                reply_text = msg.content

            if not tool_calls:
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content,
                    "tool_calls": [tc.model_dump() for tc in tool_calls],
                }
            )
            for tc in tool_calls:
                try:
                    params = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    params = {}
                result = execute_action(data, tc.function.name, params)
                actions_done.append(result)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    }
                )

        save_data(data)

    tg_send(chat_id, reply_text or "Готово.")


def execute_action(data, name, params):
    if name == "add_task":
        section = params.get("section", "todo")
        if section not in SECTIONS:
            section = "todo"
        task = new_task(params.get("text", "").strip(), section, params.get("due_at"))
        data[section].append(task)
        return f"Добавлено в «{SECTION_NAMES_RU[section]}» с id={task['id']}"
    if name == "complete_task":
        tid = params.get("task_id")
        for s in SECTIONS:
            for t in data[s]:
                if t["id"] == tid:
                    t["done"] = True
                    return f"Задача {tid} отмечена выполненной"
        return f"Задача {tid} не найдена"
    if name == "delete_task":
        tid = params.get("task_id")
        for s in SECTIONS:
            before = len(data[s])
            data[s] = [t for t in data[s] if t["id"] != tid]
            if len(data[s]) != before:
                return f"Задача {tid} удалена"
        return f"Задача {tid} не найдена"
    return "Неизвестное действие"


# ---------------------------------------------------------------------------
# Reminder scheduler
# ---------------------------------------------------------------------------

def check_reminders():
    if not ADMIN_CHAT_ID:
        return
    with _lock:
        data = load_data()
        now = local_now()
        changed = False
        for s in SECTIONS:
            for t in data[s]:
                if t["done"] or t.get("reminded") or not t.get("dueAt"):
                    continue
                try:
                    due = dt.datetime.fromisoformat(t["dueAt"])
                except ValueError:
                    continue
                if due <= now:
                    tg_send(
                        ADMIN_CHAT_ID,
                        f"⏰ Напоминание: {t['text']} ({SECTION_NAMES_RU[s]})",
                    )
                    t["reminded"] = True
                    changed = True
        if changed:
            save_data(data)


scheduler = BackgroundScheduler()
scheduler.add_job(check_reminders, "interval", seconds=60, id="reminders")
scheduler.start()


# ---------------------------------------------------------------------------
# Flask routes
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "ok", "configured": bool(BOT_TOKEN and client)})


@app.route("/telegram-webhook", methods=["POST"])
def telegram_webhook():
    if WEBHOOK_SECRET:
        if request.headers.get("X-Telegram-Bot-Api-Secret-Token") != WEBHOOK_SECRET:
            abort(401)

    update = request.get_json(silent=True) or {}
    message = update.get("message") or update.get("edited_message")
    if not message:
        return jsonify({"ok": True})

    chat_id = str(message["chat"]["id"])
    text = message.get("text", "")

    global ADMIN_CHAT_ID
    if not ADMIN_CHAT_ID:
        ADMIN_CHAT_ID = chat_id
        tg_send(
            chat_id,
            "Привет! Я вижу тебя первый раз.\n\n"
            f"Твой chat_id: <code>{chat_id}</code>\n\n"
            "Чтобы напоминания точно приходили именно тебе (а не первому встречному), "
            "сохрани это значение в переменную окружения ADMIN_CHAT_ID на сервере и перезапусти бота. "
            "А пока я запомнил тебя как временного адресата и уже могу записывать задачи.",
        )
        return jsonify({"ok": True})

    if chat_id != ADMIN_CHAT_ID:
        tg_send(chat_id, "Этот бот настроен для другого пользователя.")
        return jsonify({"ok": True})

    voice = message.get("voice") or message.get("audio")
    if not text and voice:
        if client is None:
            tg_send(chat_id, "Бот пока не настроен: не задан OPENAI_API_KEY на сервере.")
            return jsonify({"ok": True})
        try:
            text = transcribe_voice(voice["file_id"])
        except Exception as e:
            print("Voice transcription error:", e)
            tg_send(chat_id, "Не получилось распознать голосовое сообщение, попробуйте написать текстом.")
            return jsonify({"ok": True})
        if not text:
            tg_send(chat_id, "Не расслышала, что вы сказали — попробуйте ещё раз или напишите текстом.")
            return jsonify({"ok": True})
        tg_send(chat_id, f"🎙 Услышала: «{text}»")

    if not text:
        return jsonify({"ok": True})

    if text.strip() == "/start":
        tg_send(
            chat_id,
            "Привет! Расскажи мне о своих делах — я запишу их в планировщик "
            "и напомню в нужное время. Можно просто писать как другу: "
            "«напомни завтра в 10 позвонить в банк» или «нужно выучить английские неправильные глаголы».",
        )
        return jsonify({"ok": True})

    threading.Thread(target=handle_user_message, args=(chat_id, text), daemon=True).start()
    return jsonify({"ok": True})


def _check_secret():
    if API_SECRET and request.headers.get("X-Api-Secret") != API_SECRET:
        abort(401)


@app.route("/api/tasks", methods=["GET"])
def api_get_tasks():
    _check_secret()
    with _lock:
        return jsonify(load_data())


@app.route("/api/tasks", methods=["POST"])
def api_add_task():
    _check_secret()
    body = request.get_json(force=True)
    section = body.get("section")
    text = (body.get("text") or "").strip()
    if section not in SECTIONS:
        abort(400, "invalid section")
    with _lock:
        data = load_data()
        task = new_task(text, section, body.get("dueAt"))
        data[section].append(task)
        save_data(data)
        return jsonify(task), 201


@app.route("/api/tasks/<task_id>", methods=["PATCH"])
def api_update_task(task_id):
    _check_secret()
    body = request.get_json(force=True)
    with _lock:
        data = load_data()
        for s in SECTIONS:
            for t in data[s]:
                if t["id"] == task_id:
                    for field in ("text", "done", "dueAt", "section"):
                        if field in body:
                            t[field] = body[field]
                    if "dueAt" in body:
                        t["reminded"] = False
                    save_data(data)
                    return jsonify(t)
    abort(404)


@app.route("/api/tasks/<task_id>", methods=["DELETE"])
def api_delete_task(task_id):
    _check_secret()
    with _lock:
        data = load_data()
        for s in SECTIONS:
            before = len(data[s])
            data[s] = [t for t in data[s] if t["id"] != task_id]
            if len(data[s]) != before:
                save_data(data)
                return jsonify({"deleted": task_id})
    abort(404)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    app.run(host="0.0.0.0", port=port)
