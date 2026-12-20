"""Merge screening decisions, apply eligibility, and extract study characteristics from titles + abstracts.

Decision rules (protocol section 5):
- Records with an abstract: two LLM screeners. Both include/unsure -> include; both exclude -> exclude;
  disagreement -> docs/sr/conflicts.csv for adjudication (docs/sr/adjudication.txt, "RID inc|E#").
- Title-only records: docs/sr/ta_title_only_decisions.txt.
- Eligibility (applied to all includes, deterministic): E3b outcome outside O1-O5 (board exams, billing/coding,
  writing, image generation, segmentation-only); stream B records must be systematic reviews / meta-analyses or
  primary studies that also meet stream A.
Extraction is rule-based (regular expressions over title + abstract), so it is reproducible; the patterns are below.

Run: .venv/bin/python -I scripts/sr/extract.py
"""
import collections
import csv
import json
import re
from pathlib import Path

SR = Path(__file__).resolve().parents[2] / "docs/sr"

E3B = re.compile(r"board|certification exam|specialty certificate|examination questions|exam questions|in-service|"
                 r"billing|cpt code|medical coding|personal statement|manuscript writing|residency application|"
                 r"image generation|generat\w+ (?:synthetic )?images|diffusion model|text-to-image|"
                 r"segmentation(?!.{0,80}classif)", re.I)
SEG_ONLY = re.compile(r"segmentation", re.I)
CLASSIF = re.compile(r"classif|diagnos|detect", re.I)
REVIEW = re.compile(r"systematic review|meta-analy|scoping review|umbrella review", re.I)

FEATURES = {  # name -> pattern over title + abstract
    "fam_cnn": r"convolutional|\bcnns?\b|resnet|efficientnet|densenet|inception|convnext|mobilenet|\bvgg",
    "fam_vit": r"vision transformer|\bvit\b|swin|transformer-based|\bdeit\b",
    "fam_foundation": r"foundation model|self-supervised|dinov2|panderm|\bmonet\b|derm1m|dermlip",
    "fam_clip": r"\bclip\b|contrastive language|image-text|zero-shot",
    "fam_vlm": r"vision[- ]language|multimodal large language|\bmllms?\b|\blmms?\b|gpt-4v|gpt-4o|gpt-4 vision|llava|"
               r"skingpt|qwen-?vl|medgemma|gemini|large multimodal|vision llm",
    "fam_llm": r"large language model|\bllms?\b|chatgpt|gpt-3|gpt-4|gpt-5|chatbot|claude|llama|bard|copilot",
    "fam_rag": r"retrieval[- ]augmented|\brag\b|knowledge graph|retrieval",
    "fam_agent": r"\bagent(?:ic|s)?\b|multi-agent",
    "external_val": r"external(?:ly)? (?:validat|test|cohort|dataset)|independent test|out-of-distribution|domain shift|"
                    r"cross-dataset|generali[sz]ation|prospective",
    "skin_tone": r"skin tones?|fitzpatrick|skin of colou?r|darker skin|skin types? (?:i|v|1|5)|racial|ethnic|\bfst\b",
    "explain": r"explainab|interpretab|grad-?cam|saliency|attribution|shap\b|concept bottleneck|concepts?\b|rationale|"
               r"faithful|grounding|heatmap",
    "faithful": r"faithful|hallucinat|grounding|consisten|reproducib|instabil|framing bias|sycophan",
    "user_study": r"usability|user stud|user experience|\bsus\b|system usability|trust|readers?\b|reader study|"
                  r"participants|survey|likert|clinicians? (?:with|assisted)|human-ai|human-computer|patients? rated",
    "patient_info": r"readability|patient (?:education|information|questions|handouts?)|health literacy|"
                    r"flesch|discern|patient-facing|laypeople|lay ",
    "clinician_compare": r"dermatologists?|clinicians|physicians|residents",
    "smartphone": r"smartphone|mobile|app\b|apps\b|teledermatology|consumer",
    "prospective": r"prospective|randomi[sz]ed|clinical trial|real-world",
    "open_model": r"open[- ]source|open[- ]weight|llava|llama|qwen|medgemma|mistral|deepseek",
}
DATASETS = {
    "HAM10000": r"ham10000|ham 10000|ham-10000", "ISIC": r"\bisic", "BCN20000": r"bcn20000|bcn 20000",
    "PAD-UFES-20": r"pad-ufes", "Derm7pt": r"derm7pt|7-point|seven-point", "DDI": r"\bddi\b|diverse dermatology images",
    "Fitzpatrick17k": r"fitzpatrick ?17k", "SkinCon": r"skincon", "PH2": r"\bph2\b|ph²", "SCIN": r"\bscin\b",
    "MRA-MIDAS": r"midas", "DermNet": r"dermnet", "SD-198": r"sd-198|sd198", "Derm1M": r"derm1m",
    "MILK10k": r"milk10k", "SLICE-3D": r"slice-3d|isic 2024",
}


def load_jsonl(p):
    return {(d := json.loads(line))["rid"]: d for line in open(p)} if p.exists() else {}


def main():
    recs = {r["rid"]: r for r in csv.DictReader(open(SR / "records.csv"))}
    qw, mg = load_jsonl(SR / "screen_ta_qwen.jsonl"), load_jsonl(SR / "screen_ta_medgemma.jsonl")
    title_only = dict(re.findall(r"(R\d{4}) (\w+)", open(SR / "ta_title_only_decisions.txt").read()))
    adj_file = SR / "adjudication.txt"
    adj = dict(re.findall(r"(R\d{4}) (\w+)", open(adj_file).read())) if adj_file.exists() else {}

    ta, conflicts = {}, []
    for rid, r in recs.items():
        if rid in title_only:
            ta[rid] = ("include" if title_only[rid] == "inc" else "exclude", title_only[rid], "claude_title")
            continue
        a, b = qw.get(rid), mg.get(rid)
        if a is None or b is None:
            ta[rid] = ("pending", "", "")
            continue
        da, db = [("include" if d["decision"] in ("include", "unsure") else "exclude") for d in (a, b)]
        if da == db:
            code = "none" if da == "include" else (b["code"] if b["code"] == a["code"] else f"{a['code']}/{b['code']}")
            ta[rid] = (da, code, "agree")
        elif da == "include" and a["reason"].split()[:3] == b["reason"].split()[:3] and a["reason"] != b["reason"]:
            ta[rid] = ("include", "none", "rule_A_type_only")  # see adjudication.txt, Rule A
        elif rid in adj:
            ta[rid] = ("include" if adj[rid] == "inc" else "exclude", adj[rid], "adjudicated")
        else:
            ta[rid] = ("conflict", "", "")
            conflicts.append({"rid": rid, "qwen": f"{a['decision']} {a['reason']}", "medgemma": f"{b['decision']} {b['reason']}",
                              "title": r["title"], "pub_type": r["pub_type"], "abstract": r["abstract"][:1200]})
    with open(SR / "conflicts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["rid", "qwen", "medgemma", "title", "pub_type", "abstract"])
        w.writeheader()
        w.writerows(conflicts)

    rows = []
    for rid, (dec, code, how) in ta.items():
        r = recs[rid]
        text = f"{r['title']} {r['abstract']}"
        elig, ecode = dec, code
        if dec == "include":
            is_review = bool(REVIEW.search(text))
            if E3B.search(r["title"]) or (SEG_ONLY.search(r["title"]) and not CLASSIF.search(r["title"])):
                elig, ecode = "exclude", "E3b"
            elif r["stream"] == "B" and not is_review:
                elig, ecode = "exclude", "E7"
        row = {"rid": rid, "stream": r["stream"], "year": r["year"], "title": r["title"], "venue": r["venue"],
               "doi": r["doi"], "pub_type": r["pub_type"], "ta_decision": dec, "ta_code": code, "ta_how": how,
               "included": int(elig == "include"), "excl_code": "" if elig == "include" else ecode,
               "design": "review" if REVIEW.search(text) else "primary"}
        for k, p in FEATURES.items():
            row[k] = int(bool(re.search(p, text, re.I)))
        row["datasets"] = ";".join(k for k, p in DATASETS.items() if re.search(p, text, re.I))
        rows.append(row)
    with open(SR / "included_extraction.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    c = collections.Counter((r["ta_decision"]) for r in rows)
    inc = [r for r in rows if r["included"]]
    print("TA:", dict(c), "| conflicts:", len(conflicts), "| included after eligibility:", len(inc))
    print("exclusion codes:", collections.Counter(r["excl_code"] for r in rows if not r["included"] and r["ta_decision"] in ("include", "exclude")))


if __name__ == "__main__":
    main()
