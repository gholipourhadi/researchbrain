import argparse,json
from pathlib import Path
from .engine import Corpus,ingest,from_text
from .model import generate

def main():
    p=argparse.ArgumentParser(description="Local research evidence explorer")
    p.add_argument("files",nargs="*",type=Path);p.add_argument("--demo",action="store_true")
    p.add_argument("--query",required=True);p.add_argument("--topic",action="append",default=[])
    p.add_argument("--local-model",help="Opt in to sending retrieved excerpts to local Ollama; use only authorized corpus text")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if bool(a.files)==a.demo:p.error("Choose documents or --demo.")
    docs=[from_text("Synthetic trial A","Treatment increases uptake. The measured outcome was uptake."),
          from_text("Synthetic trial B","Treatment decreases uptake. Follow-up was short.")] if a.demo else [ingest(f) for f in a.files]
    corpus=Corpus(docs)
    answer=generate(corpus,a.query,a.local_model) if a.local_model else corpus.answer(a.query)
    report={"answer":answer,"graph":corpus.graph(),"contradiction_candidates":corpus.contradictions(),
            "coverage":corpus.gaps(a.topic)}
    text=json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)
    if a.out:a.out.write_text(text,encoding="utf-8")
    else:print(text)

if __name__=="__main__":main()
