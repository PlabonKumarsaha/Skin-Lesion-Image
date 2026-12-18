"""Systematic review search (protocol: docs/sr_protocol.md). Queries PubMed, Europe PMC, arXiv and OpenAlex,
writes one row per record to docs/sr/records_raw.csv, then deduplicates to docs/sr/records.csv.

Run: .venv/bin/python -I scripts/sr/search.py
"""
import csv
import re
import time
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

import requests

OUT = Path(__file__).resolve().parents[2] / "docs/sr"
UA = {"User-Agent": "academic-systematic-review-script/1.0"}
START = 2016

SKIN_TI = ['melanoma', '"skin lesion"', '"skin lesions"', '"skin cancer"', 'dermoscopy', 'dermoscopic',
           'dermatology', 'dermatological', '"skin disease"', '"skin diseases"']
A1 = ['"vision-language"', '"vision language"', '"large language model"', '"large language models"', 'LLM', 'LLMs',
      '"foundation model"', '"foundation models"', 'chatbot', 'chatbots', 'ChatGPT', '"GPT-4"', 'GPT-4V',
      '"retrieval-augmented"', '"retrieval augmented"', 'CLIP', '"multimodal large language"', 'Gemini']
AI = ['"deep learning"', '"artificial intelligence"', '"neural network"', 'convolutional', 'transformer']
A2 = ['"external validation"', '"external test"', '"skin tone"', '"skin tones"', 'Fitzpatrick', '"skin of color"',
      'explainable', 'explainability', 'interpretable', 'interpretability', 'usability', '"user study"', 'trust']
B = ['"systematic review"', '"meta-analysis"', 'meta-analyses']

STREAMS = {"A1": [A1], "A2": [AI, A2], "B": [AI + ['"machine learning"'], B]}


def pubmed(stream):
    def grp(terms, field):
        return "(" + " OR ".join(f"{t}[{field}]" for t in terms) + ")"
    q = " AND ".join([grp(SKIN_TI, "ti")] + [grp(g, "tiab") for g in STREAMS[stream]]) + f" AND {START}:3000[dp]"
    r = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                     params={"db": "pubmed", "term": q, "retmax": 5000, "retmode": "json"}, headers=UA, timeout=60)
    ids = r.json()["esearchresult"]["idlist"]
    rows = []
    for i in range(0, len(ids), 200):
        x = requests.post("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                          data={"db": "pubmed", "id": ",".join(ids[i:i + 200]), "retmode": "xml"}, headers=UA, timeout=120)
        for a in ET.fromstring(x.content).iter("PubmedArticle"):
            art = a.find(".//Article")
            doi = a.find(".//ArticleId[@IdType='doi']")
            pts = [p.text for p in a.iter("PublicationType")]
            rows.append({"source": "pubmed", "id": a.findtext(".//PMID"), "doi": doi.text if doi is not None else "",
                         "title": "".join(art.find("ArticleTitle").itertext()),
                         "abstract": " ".join("".join(t.itertext()) for t in art.iter("AbstractText")),
                         "year": a.findtext(".//PubDate/Year") or (a.findtext(".//PubDate/MedlineDate") or "")[:4],
                         "venue": a.findtext(".//Journal/Title") or "", "pub_type": "; ".join(pts)})
        time.sleep(0.4)
    return q, rows


def europepmc(stream):
    def grp(terms, field):
        return "(" + " OR ".join(f"{field}:{t}" for t in terms) + ")"
    q = " AND ".join([grp(SKIN_TI, "TITLE")] + [grp(g, "ABSTRACT") for g in STREAMS[stream]]) + \
        f" AND PUB_YEAR:[{START} TO 2030] AND SRC:PPR"  # preprints only; journal records come from PubMed/OpenAlex
    rows, cursor = [], "*"
    while True:
        r = requests.get("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                         params={"query": q, "format": "json", "pageSize": 1000, "cursorMark": cursor,
                                 "resultType": "core"}, headers=UA, timeout=120).json()
        for d in r.get("resultList", {}).get("result", []):
            rows.append({"source": "europepmc", "id": d.get("id", ""), "doi": d.get("doi", ""),
                         "title": d.get("title", ""), "abstract": re.sub("<[^>]+>", "", d.get("abstractText", "")),
                         "year": d.get("pubYear", ""), "venue": d.get("bookOrReportDetails", {}).get("publisher", "preprint"),
                         "pub_type": "preprint"})
        nxt = r.get("nextCursorMark")
        if not nxt or nxt == cursor or not r.get("resultList", {}).get("result"):
            break
        cursor = nxt
    return q, rows


def arxiv(stream):
    def grp(terms, field):
        return "(" + " OR ".join(f"{field}:{t}" for t in terms) + ")"
    skin = [t for t in SKIN_TI if t not in ("dermatological",)]
    q = " AND ".join([grp(skin, "ti")] + [grp(g, "abs") for g in STREAMS[stream]])
    rows, start = [], 0
    ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
    while True:
        r = requests.get("http://export.arxiv.org/api/query", params={"search_query": q, "start": start,
                         "max_results": 500}, headers=UA, timeout=120)
        entries = ET.fromstring(r.content).findall("a:entry", ns)
        for e in entries:
            yr = e.findtext("a:published", "", ns)[:4]
            if int(yr or 0) < START:
                continue
            rows.append({"source": "arxiv", "id": e.findtext("a:id", "", ns).rsplit("/", 1)[-1],
                         "doi": e.findtext("x:doi", "", ns), "title": " ".join(e.findtext("a:title", "", ns).split()),
                         "abstract": " ".join(e.findtext("a:summary", "", ns).split()), "year": yr,
                         "venue": "arXiv", "pub_type": "preprint"})
        if len(entries) < 500:
            break
        start += 500
        time.sleep(3)
    return q, rows


def openalex(stream):
    """OpenAlex: title must contain a skin term; title+abstract must contain the stream's AI terms."""
    def grp(terms):
        return "(" + " OR ".join(terms) + ")"
    skin = grp(SKIN_TI)
    ai = " AND ".join(grp(g) for g in STREAMS[stream])
    flt = f"title.search:{skin},title_and_abstract.search:{ai},from_publication_date:{START}-01-01"
    rows, page = [], 1
    while page:
        for attempt in range(6):  # no API key: shared budget, so back off on errors
            resp = requests.get("https://api.openalex.org/works", params={"filter": flt, "per-page": 100,
                                "page": page}, headers=UA, timeout=120)
            try:
                if resp.ok:
                    resp.json()
                    break
            except ValueError:  # truncated body
                pass
            time.sleep(5 * (attempt + 1))
        resp.raise_for_status()
        r = resp.json()
        for w in r.get("results", []):
            inv = w.get("abstract_inverted_index") or {}
            words = sorted((p, k) for k, ps in inv.items() for p in ps)
            src = (w.get("primary_location") or {}).get("source") or {}
            rows.append({"source": "openalex", "id": w["id"].rsplit("/", 1)[-1],
                         "doi": (w.get("doi") or "").replace("https://doi.org/", ""), "title": w.get("title") or "",
                         "abstract": " ".join(k for _, k in words), "year": str(w.get("publication_year") or ""),
                         "venue": src.get("display_name") or "", "pub_type": w.get("type") or ""})
        page = page + 1 if page * 100 < r["meta"]["count"] else None  # page paging: cursor needs an API key
        time.sleep(0.5)
    return flt, rows


def norm(t):
    return re.sub(r"[^a-z0-9]", "", t.lower())[:120]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    allrows, log = [], []
    for stream in STREAMS:
        for fn in (pubmed, europepmc, arxiv, openalex):
            if stream == "A2" and fn is openalex:
                # Deviation (logged): OpenAlex's stemmed search returns ~9,000-9,900 mostly irrelevant hits for A2
                # (tested 2026-12-18), against 388 in PubMed; A2 relies on PubMed, Europe PMC and arXiv.
                log.append({"date": date.today().isoformat(), "stream": stream, "database": "openalex", "n": 0,
                            "query": "SKIPPED: stemmed search too broad (~9,900 hits); see code comment"})
                continue
            try:
                q, rows = fn(stream)
            except Exception as e:  # record the failure in the search log rather than hide it
                q, rows = f"ERROR {e!r}", []
            for r in rows:
                r["stream"] = stream
            allrows += rows
            log.append({"date": date.today().isoformat(), "stream": stream, "database": fn.__name__,
                        "n": len(rows), "query": q})
            print(stream, fn.__name__, len(rows), flush=True)
    fields = ["stream", "source", "id", "doi", "title", "abstract", "year", "venue", "pub_type"]
    with open(OUT / "records_raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(allrows)
    with open(OUT / "search_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["date", "stream", "database", "n", "query"])
        w.writeheader()
        w.writerows(log)
    # Deduplicate by DOI, then by normalised title. Keep the record with the longest abstract; merge streams.
    best = {}
    for r in allrows:
        if not r["title"].strip():
            continue
        key = ("doi", r["doi"].lower()) if r["doi"] else ("t", norm(r["title"]))
        tkey = ("t", norm(r["title"]))
        k = key if key in best else (tkey if tkey in best else key)
        if k in best:
            b = best[k]
            b["stream"] = "+".join(sorted(set(b["stream"].split("+")) | {r["stream"]}))
            b["source"] = "+".join(sorted(set(b["source"].split("+")) | {r["source"]}))
            if len(r["abstract"]) > len(b["abstract"]):
                b.update({x: r[x] for x in ("abstract",)})
            if not b["doi"] and r["doi"]:
                b["doi"] = r["doi"]
        else:
            best[k] = dict(r)
            best.setdefault(tkey, best[k])
    uniq = list({id(v): v for v in best.values()}.values())
    for i, r in enumerate(uniq):
        r["rid"] = f"R{i:04d}"
    with open(OUT / "records.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["rid"] + fields)
        w.writeheader()
        w.writerows(uniq)
    print("raw", len(allrows), "unique", len(uniq))


if __name__ == "__main__":
    main()
