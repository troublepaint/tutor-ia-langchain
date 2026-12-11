import os
import uuid

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Tutor IA", page_icon="🎓")

# En la nube (Streamlit Cloud) las claves vienen de "Secrets", no del .env
for clave in ("GOOGLE_API_KEY", "DATABASE_URL", "SUPABASE_URL", "SUPABASE_KEY", "MODELO"):
    if clave not in os.environ:
        try:
            if clave in st.secrets:
                os.environ[clave] = str(st.secrets[clave])
        except Exception:
            pass

from supabase import create_client

import agente


# ---------------------------------------------------------------------
# Tabla de conversaciones: relaciona cada thread_id con su usuario
# ---------------------------------------------------------------------
@st.cache_resource
def preparar_tabla():
    with agente.pool.connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversaciones (
                thread_id   TEXT PRIMARY KEY,
                user_id     TEXT NOT NULL,
                titulo      TEXT NOT NULL,
                creada      TIMESTAMPTZ DEFAULT now(),
                actualizada TIMESTAMPTZ DEFAULT now()
            )
            """
        )
    return True


preparar_tabla()


def listar_conversaciones(user_id):
    with agente.pool.connection() as conn:
        return conn.execute(
            "SELECT thread_id, titulo FROM conversaciones WHERE user_id = %s ORDER BY actualizada DESC",
            (user_id,),
        ).fetchall()


def guardar_conversacion(thread_id, user_id, titulo):
    with agente.pool.connection() as conn:
        conn.execute(
            """
            INSERT INTO conversaciones (thread_id, user_id, titulo) VALUES (%s, %s, %s)
            ON CONFLICT (thread_id) DO UPDATE SET actualizada = now()
            WHERE conversaciones.user_id = EXCLUDED.user_id
            """,
            (thread_id, user_id, titulo),
        )


def es_de_usuario(thread_id, user_id):
    with agente.pool.connection() as conn:
        fila = conn.execute(
            "SELECT 1 FROM conversaciones WHERE thread_id = %s AND user_id = %s",
            (thread_id, user_id),
        ).fetchone()
    return fila is not None


def eliminar_conversacion(thread_id, user_id):
    if not es_de_usuario(thread_id, user_id):
        return
    with agente.pool.connection() as conn:
        conn.execute("DELETE FROM conversaciones WHERE thread_id = %s AND user_id = %s", (thread_id, user_id))
    try:
        agente.checkpointer.delete_thread(thread_id)
    except Exception:
        pass


# ---------------------------------------------------------------------
# Autenticación con Supabase Auth (un cliente por sesión del navegador)
# ---------------------------------------------------------------------
def supabase():
    if "sb" not in st.session_state:
        st.session_state.sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
    return st.session_state.sb


def pantalla_login():
    st.title("🎓 Tutor IA")
    st.caption("Asistente académico con LangChain, RAG y herramientas")
    entrar, registrar = st.tabs(["Iniciar sesión", "Registrarse"])
    with entrar:
        correo = st.text_input("Correo", key="in_correo")
        clave = st.text_input("Contraseña", type="password", key="in_clave")
        if st.button("Entrar"):
            try:
                res = supabase().auth.sign_in_with_password({"email": correo, "password": clave})
                st.session_state.usuario = {"id": res.user.id, "email": res.user.email}
                st.session_state.thread_id = str(uuid.uuid4())
                st.session_state.mensajes = []
                st.rerun()
            except Exception:
                st.error("Correo o contraseña incorrectos.")
    with registrar:
        correo2 = st.text_input("Correo", key="reg_correo")
        clave2 = st.text_input("Contraseña (mínimo 6 caracteres)", type="password", key="reg_clave")
        if st.button("Crear cuenta"):
            try:
                supabase().auth.sign_up({"email": correo2, "password": clave2})
                st.success("Cuenta creada. Ahora inicia sesión.")
            except Exception as e:
                st.error(f"No se pudo crear la cuenta: {e}")


if "usuario" not in st.session_state:
    pantalla_login()
    st.stop()

usuario = st.session_state.usuario

# ---------------------------------------------------------------------
# Barra lateral: conversaciones del usuario
# ---------------------------------------------------------------------
with st.sidebar:
    st.write(f"👤 {usuario['email']}")
    if st.button("Cerrar sesión"):
        try:
            supabase().auth.sign_out()
        except Exception:
            pass
        for k in ("usuario", "thread_id", "mensajes", "sb"):
            st.session_state.pop(k, None)
        st.rerun()

    st.divider()
    if st.button("➕ Nueva conversación", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.mensajes = []
        st.rerun()

    st.subheader("Mis conversaciones")
    for conv in listar_conversaciones(usuario["id"]):
        tid = conv["thread_id"]
        col1, col2 = st.columns([5, 1])
        actual = "▶ " if tid == st.session_state.thread_id else ""
        if col1.button(actual + conv["titulo"], key=f"abrir_{tid}", use_container_width=True):
            if es_de_usuario(tid, usuario["id"]):
                st.session_state.thread_id = tid
                st.session_state.mensajes = agente.historial(tid)
                st.rerun()
        if col2.button("🗑", key=f"borrar_{tid}"):
            eliminar_conversacion(tid, usuario["id"])
            if tid == st.session_state.thread_id:
                st.session_state.thread_id = str(uuid.uuid4())
                st.session_state.mensajes = []
            st.rerun()

# ---------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------
st.title("🎓 Tutor IA")

for m in st.session_state.mensajes:
    with st.chat_message(m["rol"]):
        st.markdown(m["texto"])
        if m.get("fuentes"):
            st.caption("📚 Fuentes: " + " · ".join(m["fuentes"]))

pregunta = st.chat_input("Pregunta sobre tus documentos, el clima o algo actual...")
if pregunta:
    tid = st.session_state.thread_id
    guardar_conversacion(tid, usuario["id"], pregunta[:40])
    st.session_state.mensajes.append({"rol": "user", "texto": pregunta})
    with st.chat_message("user"):
        st.markdown(pregunta)
    with st.chat_message("assistant"):
        with st.spinner("Pensando..."):
            try:
                respuesta, fuentes = agente.responder(tid, pregunta)
            except Exception as e:
                respuesta, fuentes = f"⚠️ Error al consultar el modelo (puede ser el límite gratuito de Gemini): {e}", []
        st.markdown(respuesta)
        if fuentes:
            st.caption("📚 Fuentes: " + " · ".join(fuentes))
    st.session_state.mensajes.append({"rol": "assistant", "texto": respuesta, "fuentes": fuentes})
    st.rerun()