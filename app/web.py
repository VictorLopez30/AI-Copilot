import base64
import os
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  
from dotenv import load_dotenv  

from core.conversation import ConversationState, update_state  
from services.llm import LLMClient  

try:
    from streamlit_calendar import calendar  
except Exception:  
    calendar = None

load_dotenv(dotenv_path=ROOT / ".env")


def get_state() -> ConversationState:
    if "conversation" not in st.session_state:
        st.session_state.conversation = ConversationState()
    if "show_limit_modal" not in st.session_state:
        st.session_state.show_limit_modal = False
    if "last_fallback_msg" not in st.session_state:
        st.session_state.last_fallback_msg = None
    return st.session_state.conversation


def get_client() -> LLMClient:
    if "llm_client" not in st.session_state:
        st.session_state.llm_client = LLMClient()
    return st.session_state.llm_client


def handle_user_input(user_text: str) -> Tuple[str, bool]:
    state = get_state()
    llm = get_client()
    result = update_state(state, user_text)

    if result["response"]:
        if result.get("final"):
            st.session_state.show_limit_modal = True
        return result["response"], False

    llm_result = llm.generate(result["messages"] or [])
    reply = llm_result.content
    if llm_result.fallback:
        state.fallbacks += 1
        st.session_state.last_llm_error = llm_result.error
        st.session_state.last_fallback_msg = (
            f"Se uso fallback por un error de la API. Detalle: {llm_result.error}"
            if llm_result.error
            else "Se uso fallback por un error de la API."
        )
    else:
        st.session_state.last_fallback_msg = None
    state.append_assistant(reply)
    return reply, llm_result.fallback


st.set_page_config(page_title="AI Copilot", page_icon="AI", layout="centered")
logo_path = ROOT / "app" / "logo.svg"
if logo_path.exists():
    svg_b64 = base64.b64encode(logo_path.read_bytes()).decode("utf-8")
    st.markdown(
        f"<div style='display:flex;justify-content:center;'>"
        f"<img src='data:image/svg+xml;base64,{svg_b64}' style='width:260px;' alt='AI Copilot logo' />"
        f"</div>",
        unsafe_allow_html=True,
    )
st.markdown(
    "Chat breve con memoria corta. Intents disponibles:<br>"
    "- `/nota <texto>` guarda una nota rápida.<br>"
    "- `/recordatorio <texto>` guarda un recordatorio.<br>"
    "- `/agenda <fecha> [hora] <título>` agenda un evento (fechas `YYYY-MM-DD` o `DD/MM/YYYY`, hora opcional `HH:MM`).<br>"
    "- `/busqueda <texto>` respuesta breve tipo buscador.",
    unsafe_allow_html=True,
)

state = get_state()
llm = get_client()

turn_info = f"Turnos usados: {state.turns}/{state.max_turns}"
st.progress(min(state.turns / state.max_turns, 1.0))
st.text(turn_info)

for msg in state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

used_fallback = False
if st.session_state.get("show_limit_modal"):
    modal = st.container()
    with modal:
        st.markdown(
            """
            <div style="
                border:1px solid #3a3a3a;
                background:#111;
                padding:16px;
                border-radius:12px;
                box-shadow:0 8px 18px rgba(0,0,0,0.45);
                text-align:center;
                max-width:420px;
                margin:0 auto;">
            <strong>Hemos llegado al límite de turnos (20).</strong><br>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _, btn_c2, _ = st.columns([1, 1, 1])
        with btn_c2:
            if st.button("Aceptar", key="limit_modal_ok_center"):
                st.session_state.show_limit_modal = False
                rerun_fn = getattr(st, "rerun", None)
                if rerun_fn:
                    rerun_fn()
                else:
                    st.session_state.show_limit_modal = False
    st.stop()
else:
    prompt = st.chat_input("Escribe aqui")
    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)
        reply, used_fallback = handle_user_input(prompt)
        with st.chat_message("assistant"):
            st.markdown(reply)

if st.session_state.get("last_fallback_msg"):
    st.warning(st.session_state.last_fallback_msg)


st.divider()
st.subheader("Notas y recordatorios")
col1, col2 = st.columns(2)


def render_cards(items: List[str], empty_text: str) -> None:
    if not items:
        st.markdown(
            "<div style='padding:8px;border-radius:8px;border:1px solid #444;'>"
            f"{empty_text}</div>",
            unsafe_allow_html=True,
        )
        return
    for item in items:
        st.markdown(
            "<div style='padding:10px;margin-bottom:8px;border-radius:10px;"
            "border:1px solid #3a3a3a;background:#111;'>"
            f"- {item}</div>",
            unsafe_allow_html=True,
        )


with col1:
    st.markdown("**Notas**")
    render_cards(state.notes, "(sin notas)")
with col2:
    st.markdown("**Recordatorios**")
    render_cards(state.reminders, "(sin recordatorios)")

st.markdown("**Agenda (calendario)**")


def agenda_events_from_state(agenda_items: List[str]):
    events = []
    for item in agenda_items:
        if " - " not in item:
            continue
        date_part, title = item.split(" - ", 1)
        lower_dp = date_part.lower()
        all_day = "(todo el dia)" in lower_dp
        date_str = date_part.replace("(todo el dia)", "").strip()
        if not date_str:
            continue
        start = date_str
        time_part = None
        if not all_day and " " in date_part:
            start = date_part.strip()
            parts = date_part.split()
            if len(parts) >= 2:
                time_part = parts[1]
        events.append(
            {
                "title": ".",
                "extendedProps": {
                    "description": title.strip() or "(sin titulo)",
                    "raw": item,
                    "time": time_part,
                },
                "start": start,
                "allDay": all_day,
            }
        )
    return events


events = agenda_events_from_state(state.agenda)
selection = None
if calendar:
    custom_css = """
    .fc-daygrid-event { justify-content:center; align-items:center; padding:0!important; min-height:18px; }
    .fc-daygrid-event-dot { margin:0 auto; width:14px; height:14px; background:#3ba7ff; }
    .fc-daygrid-event .fc-event-title { display:none; }
    """
    st.info("Haz clic en un punto azul para ver los eventos de ese día.")
    cal_container = st.container()
    try:
        with cal_container:
            selection = calendar(
                events=events or [],
                options={
                    "initialView": "dayGridMonth",
                    "displayEventTime": False,
                    "eventDisplay": "list-item",
                    "locale": "es",
                    "buttonText": {"today": "hoy", "month": "mes", "week": "semana", "day": "día"},
                },
                custom_css=custom_css,
                key="agenda_calendar",
            )
    except Exception as exc:  
        selection = None
        st.warning(f"El calendario tuvo un problema al renderizarse: {exc}")

    if "event_overlay_date" not in st.session_state:
        st.session_state.event_overlay_date = None
    if selection:
        event_click = selection.get("eventClick")
        if event_click and event_click.get("event"):
            clicked_start = event_click["event"].get("start")
            if clicked_start:
                st.session_state.event_overlay_date = clicked_start.split("T")[0]
        if selection.get("dateClick"):
            st.session_state.event_overlay_date = None
else:
    st.info("Calendario no disponible (instala streamlit-calendar).")

overlay_date = st.session_state.get("event_overlay_date")
if overlay_date:
    overlays = []
    for ev in events:
        if ev.get("start", "").startswith(overlay_date):
            props = ev.get("extendedProps", {}) or {}
            desc = props.get("description", "(sin descripcion)")
            time_part = props.get("time")
            overlays.append(f"{time_part} - {desc}" if time_part else desc)
    if overlays:
        st.markdown(
            f"""
            <div style="
                position:sticky;
                width:100%;
                bottom:80px;
                z-index:50;
                ">
              <div style="
                  margin:0 auto;
                  z-index:51;
                  background:#0e1117;
                  border:1px solid #3a3a3a;
                  border-radius:10px;
                  padding:12px;
                  box-shadow:0 8px 16px rgba(0,0,0,0.35);
                  max-width:420px;">
                <b>Eventos {overlay_date}</b>
                <ul>
                  {"".join(f"<li>{desc}</li>" for desc in overlays)}
                </ul>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:20px;'></div>", unsafe_allow_html=True)

metrics = llm.metrics()
st.markdown(
    f"Latencia p50: {metrics.get('p50_ms')} ms · p95: {metrics.get('p95_ms')} ms · "
    f"Reintentos: {llm.retries} · Fallbacks: {state.fallbacks} · "
    f"Prompt tok prom: {metrics.get('avg_prompt_tokens')} · "
    f"Completion tok prom: {metrics.get('avg_completion_tokens')}"
)

if os.getenv("APP_FREEMIUM_LIMIT"):
    st.info("Modo freemium activo. Limites estrictos de tokens/turnos.")


