# ArgosRAG

*A RAG (Retrieval-Augmented Generation) pipeline using local documents, multilingual support, and local LLMs through Ollama.*

## 📅 English Summary

**ArgosRAG** is an open-source, CLI-first pipeline for Retrieval-Augmented Generation (RAG). It enables intelligent question-answering based strictly on a local corpus of PDF documents. It supports:

* ✉️ Multilingual PDF ingestion (Spanish, English, French, Catalan, Basque, Portuguese, Italian)
* ⚖️ Semantic search via FAISS and `bge-m3` embeddings
* 🧰 LLM-based answer generation using [Ollama](https://ollama.com) (e.g. `gemma:2b`, `llama3`, etc.)
* ✏️ JSON output with source fragments and confidence scores
* ⚙ Fully offline, local-first pipeline (no API keys required)

### Folder Structure

```
ArgosRAG/
├── Data/           # Source PDFs
├── Input/          # Input questions (JSON)
├── Output/         # Saved outputs and indexes
├── SRC/            # Core scripts (chunking, retrieval, CLI)
├── run.sh          # Entry-point CLI script
├── requirements.txt
└── README.md
```

### How It Works

1. PDFs are chunked and embedded.
2. A FAISS index is built locally.
3. Questions are answered by retrieving top-K fragments.
4. A local LLM generates a response using only retrieved info.

### Quick Start

```bash
chmod +x run.sh
./run.sh --build        # Step 1: ingest PDFs and build index
./run.sh -i             # Step 2: run interactive mode on questions.json
```

> Questions must be in `Input/questions.json`, format:

```json
[
  "¿Qué es la Agenda 2030 y cuáles son sus dimensiones principales?",
  "¿Qué cinco ejes centrales estructuran la Agenda 2030?"
]
```
## 🇪🇸 Descripción en Español

# ArgosRAG

*Un sistema de RAG (Generación Aumentada por Recuperación) completamente local, con soporte multilingüe, orientado a documentos PDF y preguntas en lenguaje natural.*

---

## 🌟 Descripción General

**ArgosRAG** es un pipeline de RAG (Retrieval-Augmented Generation) desarrollado para responder preguntas en lenguaje natural a partir de un conjunto de documentos PDF multilingües. El sistema se apoya en embeddings semánticos para recuperar fragmentos relevantes y utiliza modelos de lenguaje locales (LLMs) mediante [Ollama](https://ollama.com) para generar respuestas fundamentadas en el contenido de los documentos.

## 🔧 Tecnologías Utilizadas

* **Embeddings**: [`bge-m3`](https://huggingface.co/BAAI/bge-m3) para compatibilidad multilingüe.
* **Vector DB**: [FAISS](https://github.com/facebookresearch/faiss) para recuperación semántica.
* **LLM**: Modelos locales mediante Ollama (recomendado `gemma:2b`, `llama3`, etc).
* **Parsers**: [`pdfplumber`](https://github.com/jsvine/pdfplumber) para extracción de texto por página.
* **CLI**: Shell script para automatizar flujo.

---

## 📂 Estructura del Proyecto

```
ArgosRAG/
├── Data/           # Documentos PDF (fuente)
├── Input/          # Preguntas (JSON o DOCX)
├── Output/         # Resultados y índices generados
├── SRC/            # Código fuente (ingesta, chunking, recuperación)
├── run.sh          # Script CLI de ejecución
├── requirements.txt
└── README.md
```

---

## 🚀 Instalación Rápida

### 1. Clona el repositorio:

```bash
git clone https://github.com/alejandrobarreracarvajal/ArgosRAG.git
cd ArgosRAG
```

### 2. Instala dependencias:

```bash
pip install -r requirements.txt
```

### 3. Asegúrate de tener [Ollama](https://ollama.com) instalado y funcionando:

```bash
ollama run gemma:2b  # o el modelo que prefieras
```

---

## 📅 Flujo de Trabajo

### Paso 1: Ingesta y creación del índice

Procesa los documentos PDF, extrae el texto por página, detecta el idioma, los fragmenta y construye un índice vectorial:

```bash
./run.sh --build
```

Esto genera:

* `Output/ingested_pages.json`
* `Output/chunks.json`
* `Output/faiss.index`

### Paso 2: Ejecutar modo interactivo

Lee un archivo `questions.json` en la carpeta `Input/` y responde una por una:

```bash
./run.sh -i
```

Formato de preguntas:

```json
[
  "¿Qué es la Agenda 2030 y cuáles son sus dimensiones principales?",
  "¿Qué cinco ejes centrales estructuran la Agenda 2030?"
]
```

Por cada pregunta, se recuperan los fragmentos más relevantes y se genera una respuesta usando el modelo LLM configurado.

---

## 📄 Ejemplo de Salida

```
{
  "answer": "La Agenda 2030 es un acuerdo integral, multidimensional (aborda la dimensión económica, la social y la ambiental del desarrollo sostenible) y de aplicación universal firmado por los Estados miembros de Naciones Unidas. Es un plan de acción para las personas, para el planeta y para la prosperidad, que busca fortalecer la paz universal con más libertad.",
  "sources": [
    {
      "chunk_id": "Español_p1_c0",
      "doc_id": "Español",
      "page": 1,
      "score": 0.704308032989502,
      "excerpt": "FICHA EXPLICATIVA PROJECT DESCRIPTION ¿QUÉ ES LA AGENDA 2030? La Agenda 2030 es un acuerdo integral, multidimensional (aborda la dimensión económica, la social y la ambiental del desarrollo sostenible) y de aplicación universal firmado por los Estados miembros de Naciones Unidas. Este plan de acción…"
    },
    {
      "chunk_id": "Portugues_p1_c0",
      "doc_id": "Portugues",
      "page": 1,
      "score": 0.6467094421386719,
      "excerpt": "Transformando Nosso Mundo: A Agenda 2030 para o Desenvolvimento Sustentável Preâmbulo Esta Agenda é um plano de ação para as pessoas, para o planeta e para a prosperidade. Ela também busca fortalecer a paz universal com mais liberdade."
    }
  ]
}
```

---

## 💼 Autor y Licencia

Creado por **[Alejandro Barrera Carvajal](https://github.com/alejandrobarreracarvajal)**

* Repositorio: [ArgosRAG](https://github.com/alejandrobarreracarvajal/ArgosRAG)

---