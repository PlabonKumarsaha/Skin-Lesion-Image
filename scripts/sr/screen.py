"""Title/abstract screening with two local open LLMs as independent, blinded screeners (protocol section 5).

Each screener sees only the eligibility criteria and one record; decisions are cached per record (JSONL), so runs
resume. "unsure" counts as include at this stage (high-recall rule). Conflicts go to adjudication.

Run: .venv/bin/python -I scripts/sr/screen.py --screener qwen [--limit 20]
"""
import argparse
import csv
import json
import re
from pathlib import Path

SR = Path(__file__).resolve().parents[2] / "docs/sr"
SCREENERS = {"qwen": "mlx-community/Qwen2.5-VL-7B-Instruct-4bit", "medgemma": "mlx-community/medgemma-1.5-4b-it-4bit"}

CRITERIA = """You are helping screen research papers for a systematic review about AI for skin lesions.
Read the title and abstract below, then answer four yes/no questions about it.

Q1 skin: Is the paper about skin lesions, skin cancer, melanoma of the skin, or another skin disease?
   (Answer no for uveal/eye melanoma, histopathology or whole-slide images, surgical clips,
   or pure genomics/drug-therapy papers.)
Q2 ai: Does the paper build, test or evaluate an AI or machine-learning system? Any of these counts as yes:
   CNN, deep learning, vision transformer, CLIP, foundation model, vision-language model, large language model,
   chatbot, ChatGPT, GPT-4, Gemini, Claude, Llama, retrieval-augmented generation, or any AI app or algorithm.
Q3 results: Does the abstract report measured results (numbers such as accuracy, AUROC, sensitivity, scores,
   agreement, ratings, or a statistical comparison)?
Q4 type: Which type is it? "primary" (a study that collects or analyses data), "review" (a systematic review or
   meta-analysis), or "other" (editorial, commentary, letter, narrative review, perspective, protocol).

Answer with ONLY this JSON, no other text:
{"skin": "yes"|"no", "ai": "yes"|"no", "results": "yes"|"no", "type": "primary"|"review"|"other"}"""


def records():
    with open(SR / "records.csv") as f:
        return list(csv.DictReader(f))


def parse(text):
    """Turn the four checklist answers into a decision with the protocol's ordered exclusion codes."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = {k: str(v).lower() for k, v in json.loads(m.group(0)).items()} if m else {}
    except (json.JSONDecodeError, AttributeError):
        d = {}
    if not {"skin", "ai", "results", "type"} <= d.keys():
        return "unsure", "parse", ""  # unparseable -> adjudication, never a silent exclusion
    reason = f"skin={d['skin']} ai={d['ai']} results={d['results']} type={d['type']}"
    if d["skin"] == "no":
        return "exclude", "E1", reason
    if d["ai"] == "no":
        return "exclude", "E2", reason
    if d["type"] == "other":
        return "exclude", "E4", reason
    if d["results"] == "no":
        return "exclude", "E3", reason
    return "include", "none", reason


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--screener", choices=SCREENERS, required=True)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    model, processor = load(SCREENERS[a.screener])
    out = SR / f"screen_ta_{a.screener}.jsonl"
    done = {json.loads(line)["rid"] for line in open(out)} if out.exists() else set()
    recs = records()[: a.limit] if a.limit else records()
    with open(out, "a") as f:
        for r in recs:
            if r["rid"] in done:
                continue
            if len(r["abstract"]) < 100:  # title-only records go straight to human-style adjudication
                f.write(json.dumps({"rid": r["rid"], "decision": "unsure", "code": "no_abstract", "reason": "",
                                    "raw": ""}) + "\n")
                continue
            text = (f"{CRITERIA}\n\nRECORD\nTitle: {r['title']}\nPublication type: {r['pub_type']}\nYear: {r['year']}\n"
                    f"Abstract: {r['abstract'][:3000] or '(no abstract available)'}")
            prompt = apply_chat_template(processor, model.config, text, num_images=0)
            raw = generate(model, processor, prompt, max_tokens=60, temperature=0.0, verbose=False)
            raw = raw.text if hasattr(raw, "text") else str(raw)
            dec, code, reason = parse(raw)
            f.write(json.dumps({"rid": r["rid"], "decision": dec, "code": code, "reason": reason, "raw": raw}) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
