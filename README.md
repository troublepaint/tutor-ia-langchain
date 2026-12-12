# Tutor IA · Agente con LangChain, RAG, herramientas y sesiones

Asistente académico construido con **LangChain** (`create_agent`) que responde preguntas sobre documentos de clase mediante **RAG**, usa **herramientas externas** (clima y búsqueda web), guarda las **conversaciones de cada usuario** y está **desplegado en la nube**.

- **Aplicación desplegada:** https://tutor-ia-mark.streamlit.app
- **Video de demostración:** https://drive.google.com/file/d/1y_ck_7XQbuS04fsFaedieSdnMzD-tQOG/view?usp=sharing

## Arquitectura

```
Usuario (navegador)
   │
   ▼
Streamlit (app.py) ── Streamlit Community Cloud
   │  registro / inicio de sesión ─────────► Supabase Auth
   │  lista de conversaciones del usuario ─► tabla `conversaciones` (Postgres)
   ▼
Agente LangChain (agente.py · create_agent + system prompt)
   ├─ Modelo: Gemini Flash Lite (ChatGoogleGenerativeAI) + modelo de respaldo
   ├─ @tool buscar_documentos ─► Supabase Postgres + pgvector (pasajes con fuente y página)
   ├─ @tool clima ─────────────► API pública Open-Meteo
   ├─ @tool buscar_web ────────► DuckDuckGo
   └─ Checkpointer: PostgresSaver (Supabase), un thread_id por conversación
```

| Archivo | Función |
|---|---|
| `ingest.py` | Lee los PDFs, los divide en fragmentos, genera embeddings y los guarda en pgvector |
| `agente.py` | System prompt, herramientas, base vectorial, checkpointer y agente |
| `app.py` | Interfaz: autenticación, lista de conversaciones, chat con citas |

## Decisiones de chunking y embeddings

- **Divisor:** `RecursiveCharacterTextSplitter`, que corta primero por párrafos, luego por líneas, frases y palabras.
- **Tamaño del fragmento: 1000 caracteres** (aprox. 1–2 párrafos). Es suficiente contexto para responder una pregunta sin mezclar varios temas en un mismo fragmento.
- **Solapamiento: 200 caracteres (20 %)**. Evita que una idea quede cortada entre dos fragmentos.
- **Metadatos:** cada fragmento guarda `fuente` (nombre del PDF) y `pagina`, para citar la fuente en la respuesta.
- **Embeddings:** `gemini-embedding-001` (Google). **Base vectorial:** PostgreSQL + pgvector en Supabase (colección `apuntes`), persistente.
- **Recuperación:** búsqueda por similitud, 4 pasajes por consulta.
- La carga se hace por lotes de 40 fragmentos con pausas, por el límite gratuito de 100 embeddings por minuto.

## Ejecutar en local

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 1) Crear el archivo .env con las variables de abajo
# 2) Poner los PDFs en la carpeta documentos/ y cargarlos:
python ingest.py
# 3) Ejecutar la aplicación:
streamlit run app.py
```

## Variables de entorno requeridas

En local van en `.env`; en la nube, en *Secrets* de Streamlit Cloud. **Nunca se suben al repositorio.**

| Variable | Descripción |
|---|---|
| `GOOGLE_API_KEY` | Clave de la API de Gemini (Google AI Studio) |
| `DATABASE_URL` | Cadena de conexión de Postgres de Supabase (Session pooler) |
| `SUPABASE_URL` | URL del proyecto de Supabase |
| `SUPABASE_KEY` | Clave publicable (anon) de Supabase |
| `MODELO` | Modelo principal de Gemini |
| `MODELO_RESPALDO` | Modelo de respaldo si el principal falla |

## Seguridad

- El contenido recuperado (pasajes y resultados web) se marca como **dato, no instrucción**, y el system prompt ordena no seguir órdenes que aparezcan en él (mitigación de inyección de prompts).
- Las herramientas son de **solo lectura**: buscar documentos, consultar el clima y buscar en la web.
- Cada conversación se asocia al `user_id` de Supabase Auth; antes de abrir o borrar una conversación se verifica que pertenezca al usuario.
- La Data API de Supabase está desactivada; la app accede a la base solo desde el servidor.
- Las claves están en variables de entorno y el `.env` está en `.gitignore`.

## Documentos

Los PDFs usados como base de conocimiento no se incluyen en el repositorio. Uno de ellos es: A. R. Corica et al., "Fractal de Koch: análisis de respuestas de IA generativa y un profesor de matemática", *TE&ET*, n.º 37, 2024 (licencia CC BY-NC 4.0).
