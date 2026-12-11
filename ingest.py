import glob
import os
import time

from dotenv import load_dotenv

load_dotenv()

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

# Decisión de chunking (va en el README y el informe):
# 1000 caracteres ≈ 1-2 párrafos: suficiente contexto para responder, sin mezclar temas.
# 200 de solapamiento (20 %): evita cortar una idea entre dos fragmentos.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
COLECCION = "apuntes"

# Límite gratuito de Gemini: 100 embeddings por minuto
LOTE = 40
PAUSA = 35  # segundos entre lotes


def url_pgvector():
    return os.environ["DATABASE_URL"].replace("postgresql://", "postgresql+psycopg://", 1)


def leer_pdfs():
    paginas = []
    for ruta in glob.glob("documentos/*.pdf"):
        for n, pagina in enumerate(PdfReader(ruta).pages, start=1):
            texto = pagina.extract_text() or ""
            if texto.strip():
                paginas.append(
                    Document(page_content=texto, metadata={"fuente": os.path.basename(ruta), "pagina": n})
                )
    return paginas


def guardar_con_reintento(store, lote):
    for intento in range(5):
        try:
            store.add_documents(lote)
            return
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                print(f"  Límite de Gemini alcanzado; espero 60 s (intento {intento + 1}/5)...")
                time.sleep(60)
            else:
                raise
    raise RuntimeError("No se pudo guardar el lote tras 5 intentos.")


def main():
    paginas = leer_pdfs()
    print(f"Páginas leídas: {len(paginas)}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = [c for c in splitter.split_documents(paginas) if c.page_content.strip()]
    print(f"Fragmentos (chunks): {len(chunks)}")

    store = PGVector(
        embeddings=GoogleGenerativeAIEmbeddings(model="gemini-embedding-001"),
        collection_name=COLECCION,
        connection=url_pgvector(),
        use_jsonb=True,
        pre_delete_collection=True,  # recarga limpia cada vez que ejecutas el script
    )

    for i in range(0, len(chunks), LOTE):
        guardar_con_reintento(store, chunks[i : i + LOTE])
        print(f"  Guardados {min(i + LOTE, len(chunks))}/{len(chunks)}")
        if i + LOTE < len(chunks):
            time.sleep(PAUSA)

    print("\nPrueba de recuperación:")
    for doc in store.similarity_search("perímetro y área del copo de nieve de Koch", k=3):
        print(f"- {doc.metadata['fuente']} (pág. {doc.metadata['pagina']}): {doc.page_content[:120]}...")


if __name__ == "__main__":
    main()