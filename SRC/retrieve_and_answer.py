#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Pipeline RAG + Ollama (solo CLI)

Recupera fragmentos relevantes vía vectordb (FAISS + embeddings bge-m3),
construye un prompt con esos fragmentos y llama a un modelo local en Ollama
(por defecto gemma3:12b) para generar una respuesta en JSON. La salida se
valida contra ANSWER_SCHEMA y, si es necesario, se intenta reparar.

Características:
- Inyecta los *scores reales* de recuperación en las fuentes del JSON final.
- Opción para normalizar scores (0-1) --rescale_scores.
- Guarda siempre la respuesta JSON en Output/ (ruta configurable con --output_dir).
- Si no se pasa --save_json, se crea un nombre automático basado en timestamp + pregunta.
- Puede devolver el dict `parsed` en lugar de imprimirlo si se pasa `return_parsed=True`.
"""

import os
import re
import json
import argparse
import subprocess
from datetime import datetime
from jsonschema import validate, ValidationError

from vectordb import search_index  # recuperación semántica (usa bge-m3 embeddings)

# ---------------------------------------------------------------------
# JSON Schema de salida
# ---------------------------------------------------------------------
ANSWER_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["answer", "sources"],
    "properties": {
        "answer": {"type": "string"},
        "sources": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["chunk_id", "doc_id", "page", "score", "excerpt"],
                "properties": {
                    "chunk_id": {"type": "string"},
                    "doc_id":   {"type": "string"},
                    "page":     {"type": "integer"},
                    "score":    {"type": "number"},
                    "excerpt":  {"type": "string"}
                },
                "additionalProperties": False
            }
        }
    },
    "additionalProperties": False
}


# ---------------------------------------------------------------------
# Ollama CLI invocation
# ---------------------------------------------------------------------
def call_llm_ollama_cli(model: str, prompt: str, timeout: int = 300) -> str:
    import tempfile

    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as tmp:
        tmp.write(prompt)
        tmp.flush()
        tmp_path = tmp.name

    try:
        result = subprocess.run(
            ["ollama", "run", model],
            stdin=open(tmp_path, 'r', encoding='utf-8'),
            capture_output=True, text=True, timeout=timeout
        )
        if result.returncode != 0:
            raise subprocess.CalledProcessError(result.returncode, result.args, result.stderr)
        return result.stdout.strip()
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


def call_llm(model: str, prompt: str, timeout: int = 300) -> str:
    """Wrapper único por si luego quieres cambiar a REST."""
    return call_llm_ollama_cli(model, prompt, timeout=timeout)


# ---------------------------------------------------------------------
# Reparación de JSON
# ---------------------------------------------------------------------
def repair_json_llm(bad: str, model: str, timeout: int = 300) -> str:
    repair_prompt = (
        "La siguiente salida JSON NO cumple el esquema requerido:\n"
        f"{bad}\n\n"
        "Corrígela para que sea un JSON VÁLIDO que cumpla EXACTAMENTE este schema:\n"
        f"{json.dumps(ANSWER_SCHEMA, indent=2)}\n\n"
        "RESPONDE SOLO con el JSON corregido, sin explicaciones."
    )
    return call_llm(model, repair_prompt, timeout=timeout)


# ---------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------
def build_prompt(question: str, retrieved: list) -> str:
    ctx_lines = []
    for i, r in enumerate(retrieved, 1):
        ctx_lines.append(
            f"FRAGMENTO {i}:\n"
            f"ID: {r['chunk_id']}\n"
            f"Documento: {r['doc_id']} (página {r['page']})\n"
            f"Score: {r['score']:.3f}\n"
            f"Contenido: {r['excerpt']}\n"
        )
    ctx_block = "\n".join(ctx_lines)

    return (
        "Eres un asistente que responde preguntas basándose SOLO en los fragmentos de documentos proporcionados.\n"
        "Si NO encuentras la información, responde EXACTAMENTE: \"No encuentro esa información en los documentos.\".\n"
        "Devuelve ÚNICAMENTE un JSON que cumpla este schema:\n"
        f"{json.dumps(ANSWER_SCHEMA, indent=2)}\n\n"
        "FRAGMENTOS DISPONIBLES:\n"
        f"{ctx_block}\n"
        f"PREGUNTA: {question}\n\n"
        "RESPUESTA (JSON únicamente):"
    )


# ---------------------------------------------------------------------
# Score injection
# ---------------------------------------------------------------------
def inject_retrieval_scores(parsed_json: dict, retrieved: list, rescale: bool = False) -> dict:
    if "sources" not in parsed_json:
        return parsed_json

    score_map = {r["chunk_id"]: float(r["score"]) for r in retrieved}
    if rescale and score_map:
        vals = list(score_map.values())
        lo, hi = min(vals), max(vals)
        span = hi - lo if hi > lo else 1.0

    for src in parsed_json["sources"]:
        cid = src.get("chunk_id")
        if cid in score_map:
            raw = score_map[cid]
            src["score"] = (raw - lo) / span if rescale and span else raw

    return parsed_json


# ---------------------------------------------------------------------
# Util: slugify & auto path
# ---------------------------------------------------------------------
def slugify(text: str, max_len: int = 60) -> str:
    slug = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    slug = slug.strip().replace(" ", "_").replace("-", "_")
    return slug[:max_len] if len(slug) > max_len else slug or "respuesta"


def auto_output_path(output_dir: str, question: str) -> str:
    ts = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    return os.path.join(output_dir, f"{ts}_{slugify(question)}.json")


# ---------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------
def retrieve_and_answer(args, return_parsed=False):
    print(f"Recuperando top {args.top_k} fragments para: «{args.question}»")
    retrieved = search_index(
        query=args.question,
        model_name=args.embedding_model,
        index_path=args.index,
        top_k=args.top_k
    )
    if not retrieved:
        print("No se encontraron fragments relevantes.")
        return None

    # Añadir excerpt
    with open(args.chunks, 'r', encoding='utf-8') as f:
        chunks_data = json.load(f)
    chunks_map = {c["chunk_id"]: c for c in chunks_data}
    for r in retrieved:
        text = chunks_map.get(r["chunk_id"], {}).get("text", "").replace("\n", " ")
        r["excerpt"] = text[:300] + ("…" if len(text) > 300 else "")

    # Mostrar top 3
    print("\nTop fragments:")
    for r in retrieved[:3]:
        print(f"- {r['chunk_id']} (score {r['score']:.3f})")

    # Construir y llamar prompt
    prompt = build_prompt(args.question, retrieved)
    llm_out = call_llm(args.model, prompt, timeout=args.timeout)
    if not llm_out:
        print("El modelo no devolvió salida.")
        return None

    # Parse/validate + repair
    parsed = None
    for i in range(3):
        try:
            start, end = llm_out.find('{'), llm_out.rfind('}')+1
            candidate = llm_out[start:end] if start>=0 and end>start else llm_out
            parsed = json.loads(candidate)
            validate(parsed, ANSWER_SCHEMA)
            break
        except Exception as e:
            print(f"JSON inválido (intento {i+1}/3): {e}")
            if i<2:
                llm_out = repair_json_llm(llm_out, args.model, timeout=args.timeout)
            else:
                print(" No se pudo obtener JSON válido.")
                return None

    # Inyectar scores y revalidar
    parsed = inject_retrieval_scores(parsed, retrieved, rescale=args.rescale_scores)
    try:
        validate(parsed, ANSWER_SCHEMA)
    except ValidationError as e:
        print(f"Post-inyección inválido: {e}")

    # Guardar
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = args.save_json or auto_output_path(args.output_dir, args.question)
    if args.save_json and not os.path.isabs(args.save_json):
        out_path = os.path.join(args.output_dir, args.save_json)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(parsed, f, ensure_ascii=False, indent=2)
    print(f"\nRespuesta guardada en: {out_path}")

    # Imprimir
    if not return_parsed:
        print("\n" + "="*40)
        print("ANSWER:", parsed["answer"])
        print("="*40)
        for s in parsed["sources"]:
            print(f"- {s['chunk_id']} (p.{s['page']}, score {s['score']:.3f})")
    else:
        return parsed


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Pipeline RAG + Ollama (solo CLI)")
    home = os.path.expanduser("~")
    base = os.path.join(home, 'ruta', 'a', 'tu', 'carpeta', 'ARgosRAG')
    out = os.path.join(base, "Output")

    p.add_argument("--question",       required=True, help="Pregunta a responder")
    p.add_argument("--model",          default="gemma3:12b", help="Modelo Ollama")
    p.add_argument("--embedding_model",default="bge-m3",     help="Modelo embeddings")
    p.add_argument("--index",          default=os.path.join(out,"faiss.index"), help="Ruta FAISS index")
    p.add_argument("--chunks",         default=os.path.join(out,"chunks.json"), help="Ruta chunks.json")
    p.add_argument("--top_k",    type=int, default=5,    help="Número de fragments")
    p.add_argument("--timeout",       type=int, default=300,  help="Timeout LLM")
    p.add_argument("--rescale_scores",action="store_true",    help="Normaliza scores")
    p.add_argument("--save_json",     help="Nombre o ruta para guardar JSON")
    p.add_argument("--output_dir",    default=out,           help="Directorio salida")

    args = p.parse_args()
    retrieve_and_answer(args)