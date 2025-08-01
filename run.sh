#!/usr/bin/env bash
#
# run.sh — Wrapper para el pipeline RAG Achilles
#
# Modo interactivo ahora también reconstruye el pipeline si detecta que faltan artefactos.
#

set -euo pipefail

### --- Localiza directorio base ---
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
PROJECT_DIR="${SCRIPT_DIR}"
DATA_DIR="${PROJECT_DIR}/Data"
OUTPUT_DIR="${PROJECT_DIR}/Output"
SRC_DIR="${PROJECT_DIR}/SRC"
PY=$(which python)

### --- Valores por defecto ---
DO_FULL=false
FORCE_NO_FULL=false
INTERACTIVE=false
QUESTION=""
TOPK=5
MODEL="gemma3:12b"
EMBED_MODEL="bge-m3"
RESCALE=false
SAVE_JSON=""
TIMEOUT=300

### --- Ayuda ---
usage() {
  sed -n '1,/^$/p' "$0" | sed '/^$/q'
  echo
  echo "Ejemplos:"
  echo "  $0 -f -q \"¿Cuántos y cuáles son los ODS?\""
  echo "  $0 -i   # Reconstruye pipeline y modo interactivo"
  exit 0
}

### --- Parseo argumentos ---
while [[ $# -gt 0 ]]; do
  case "$1" in
    -f|--full) DO_FULL=true; shift;;
    --no-full) FORCE_NO_FULL=true; shift;;
    -i|--interactive) INTERACTIVE=true; shift;;
    -q|--question) QUESTION="$2"; shift 2;;
    -k|--topk) TOPK="$2"; shift 2;;
    -m|--model) MODEL="$2"; shift 2;;
    -e|--embed) EMBED_MODEL="$2"; shift 2;;
    --rescale) RESCALE=true; shift;;
    -s|--save) SAVE_JSON="$2"; shift 2;;
    -t|--timeout) TIMEOUT="$2"; shift 2;;
    -h|--help) usage;;
    *) echo "Argumento desconocido: $1"; usage;;
  esac
done

# Si piden --no-full, anulamos full
if $FORCE_NO_FULL; then
  DO_FULL=false
fi

# Validaciones básicas
[[ -d "$SRC_DIR" ]] || { echo "No existe SRC_DIR: $SRC_DIR"; exit 1; }
[[ -d "$DATA_DIR" ]] || { echo "No existe DATA_DIR: $DATA_DIR"; exit 1; }
mkdir -p "$OUTPUT_DIR"

### rutas artefactos
INGEST_JSON="${OUTPUT_DIR}/ingested_pages.json"
CHUNKS_JSON="${OUTPUT_DIR}/chunks.json"
FAISS_INDEX="${OUTPUT_DIR}/faiss.index"
QUESTIONS_JSON="${PROJECT_DIR}/Input/questions.json"

### helper para ejecutar scripts
run_py(){
  echo -e "\n Ejecutando: $PY ${SRC_DIR}/$1 ${@:2}"
  $PY "${SRC_DIR}/$1" "${@:2}"
}

### si modo interactivo, forzamos full (reconstruir pipeline) a menos que se pida lo contrario
if $INTERACTIVE && ! $FORCE_NO_FULL; then
  DO_FULL=true
fi

### --- Pipeline completo (ingest+chunk+index) ---
if $DO_FULL; then
  echo -e "\n Ingestando PDFs..."
  run_py ingest.py --input_dir "$DATA_DIR"

  echo -e "\n Chunking textos..."
  run_py chunk.py --input "$INGEST_JSON" --output "$CHUNKS_JSON"

  echo -e "\n Construyendo índice FAISS..."
  run_py vectordb.py --action build --chunks "$CHUNKS_JSON" --index "$FAISS_INDEX"
fi

### --- Modo interactivo ---
if $INTERACTIVE; then
  echo -e "\n Modo interactivo: leyendo preguntas de ${QUESTIONS_JSON}"
  run_py interactive.py \
    --questions_json "$QUESTIONS_JSON" \
    --model "$MODEL" \
    --embedding_model "$EMBED_MODEL" \
    --index "$FAISS_INDEX" \
    --chunks "$CHUNKS_JSON" \
    --top_k "$TOPK" \
    --timeout "$TIMEOUT" \
    $( $RESCALE && echo "--rescale_scores" ) \
    --output_dir "$OUTPUT_DIR"
  exit 0
fi

### --- Pregunta única ---
# verificar artefactos
[[ -f "$FAISS_INDEX" ]] || { echo " Falta índice FAISS: $FAISS_INDEX"; exit 1; }
[[ -f "$CHUNKS_JSON" ]] || { echo " Falta chunks.json: $CHUNKS_JSON"; exit 1; }

# si no hay pregunta, salimos
if [[ -z "$QUESTION" ]]; then
  echo -e "\n Datos preparados en Output/ (sin pregunta)."
  exit 0
fi

echo -e "\n Respondiendo pregunta única: $QUESTION"
RAG_ARGS=(
  --question "$QUESTION"
  --top_k "$TOPK"
  --model "$MODEL"
  --embedding_model "$EMBED_MODEL"
  --timeout "$TIMEOUT"
  --output_dir "$OUTPUT_DIR"
)
$RESCALE && RAG_ARGS+=(--rescale_scores)
if [[ -n "$SAVE_JSON" ]]; then
  [[ "$SAVE_JSON" != /* ]] && SAVE_JSON="${OUTPUT_DIR}/${SAVE_JSON}"
  RAG_ARGS+=(--save_json "$SAVE_JSON")
fi

run_py retrieve_and_answer.py "${RAG_ARGS[@]}"

echo -e "\n Ejecución completa."