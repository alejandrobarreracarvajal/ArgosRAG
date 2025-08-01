#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Modo interactivo: lee un JSON con un array de preguntas, responde cada una con RAG
y guarda todas las preguntas y respuestas en un único JSON de salida.
"""

import os
import json
import argparse
from datetime import datetime

from vectordb import search_index
from retrieve_and_answer import retrieve_and_answer  # devuelve parsed si return_parsed=True

def extract_questions(json_path: str):
    """Carga directamente la lista de preguntas desde un JSON."""
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def interactive_run(args):
    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out_file = os.path.join(args.output_dir, f"respuestas_{timestamp}.json")

    questions = extract_questions(args.questions_json)
    print(f"Encontradas {len(questions)} preguntas en {args.questions_json}\n")

    all_responses = []
    for idx, q in enumerate(questions, start=1):
        print(f"\n--- Pregunta {idx}/{len(questions)} ---")
        print(q)

        # Construimos un namespace COMPLETO
        sub_args = argparse.Namespace(
            question=q,
            model=args.model,
            embedding_model=args.embedding_model,
            index=args.index,
            chunks=args.chunks,
            top_k=args.top_k,
            timeout=args.timeout,
            rescale_scores=args.rescale_scores,
            save_json=None,
            output_dir=args.output_dir,
            return_parsed=True
        )

        parsed = retrieve_and_answer(sub_args)
        if parsed is None:
            print("Error al procesar esta pregunta, saltando.")
            continue

        all_responses.append({
            "question": q,
            "answer": parsed["answer"],
            "sources": parsed["sources"]
        })

    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(all_responses, f, ensure_ascii=False, indent=2)

    print(f"\nTodas las respuestas guardadas en: {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Modo interactivo: preguntas desde JSON → respuestas JSON")
    home = os.path.expanduser("~")
    base = os.path.join(home, 'ruta', 'a', 'tu', 'carpeta', 'ARgosRAG')
    default_output = os.path.join(base, "Output")

    parser.add_argument(
        "--questions_json", required=True,
        help="Ruta al JSON con array de preguntas"
    )
    parser.add_argument("--model", default="gemma3:12b")
    parser.add_argument("--embedding_model", default="bge-m3")
    parser.add_argument("--index", default=os.path.join(default_output, "faiss.index"))
    parser.add_argument("--chunks", default=os.path.join(default_output, "chunks.json"))
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--rescale_scores", action="store_true")
    parser.add_argument("--output_dir", default=default_output)
    args = parser.parse_args()

    interactive_run(args)