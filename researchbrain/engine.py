"""Bounded ingestion, hybrid retrieval and traceable research exploration."""
from __future__ import annotations
from dataclasses import dataclass,asdict
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import itertools
import re
import io
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

MAX_FILE=8*1024*1024
MAX_TEXT=1_000_000
MAX_CORPUS_TEXT=2_000_000
MAX_DOCUMENTS=50
MAX_CHUNKS=2000
WORD=re.compile(r"\b[a-zA-Z][a-zA-Z0-9_-]{1,}\b")

def tokens(s):
    return [w.lower() for w in WORD.findall(s) if w.lower() not in ENGLISH_STOP_WORDS]

@dataclass(frozen=True)
class Chunk:
    id:str
    document_id:str
    title:str
    page:int
    start:int
    end:int
    text:str

@dataclass(frozen=True)
class Document:
    id:str
    title:str
    pages:tuple[str,...]

def ingest(path:Path):
    path=Path(path)
    with path.open("rb") as f:raw=f.read(MAX_FILE+1)
    if not raw or len(raw)>MAX_FILE:raise ValueError("File must be 1 byte to 8 MiB.")
    digest=hashlib.sha256(raw).hexdigest()
    if path.suffix.lower()==".pdf":
        from pypdf import PdfReader
        reader=PdfReader(io.BytesIO(raw))
        if reader.is_encrypted or len(reader.pages)>200:raise ValueError("Encrypted or over-200-page PDF.")
        pages=[];size=0
        for p in reader.pages:
            t=p.extract_text() or "";size+=len(t)
            if size>MAX_TEXT:raise ValueError("Extracted text limit exceeded.")
            pages.append(t)
    elif path.suffix.lower() in {".txt",".md"}:pages=[raw.decode("utf-8")]
    else:raise ValueError("Supported document formats: PDF, TXT, MD.")
    if not any(t.strip() for t in pages):raise ValueError("No extractable text; OCR is not provided.")
    if sum(map(len,pages))>MAX_TEXT:raise ValueError("Extracted text limit exceeded.")
    return Document(digest,path.name,tuple(pages))

def from_text(title,text):
    if not text.strip() or len(text)>MAX_TEXT:raise ValueError("Invalid text length.")
    return Document(hashlib.sha256(text.encode()).hexdigest(),title,(text,))

def chunk_document(doc,words=120,overlap=25):
    if not 0<=overlap<words:raise ValueError("Invalid chunk overlap.")
    for page,text in enumerate(doc.pages,1):
        spans=list(re.finditer(r"\S+",text))
        for i in range(0,len(spans),words-overlap):
            part=spans[i:i+words]
            start,end=part[0].start(),part[-1].end()
            id=hashlib.sha256(f"{doc.id}:{page}:{start}:{end}".encode()).hexdigest()[:24]
            yield Chunk(id,doc.id,doc.title,page,start,end,text[start:end])
            if i+words>=len(spans):break

def cite(c,quote=None):
    quote=c.text if quote is None else quote
    if not quote or quote not in c.text:raise ValueError("Quote must be in cited chunk.")
    offset=c.text.index(quote)
    return dict(chunk_id=c.id,document_id=c.document_id,title=c.title,page=c.page,
                start=c.start+offset,end=c.start+offset+len(quote),quote=quote)

class Corpus:
    def __init__(self,documents):
        unique={d.id:d for d in documents}
        self.documents=list(unique.values())
        if not 1<=len(self.documents)<=MAX_DOCUMENTS or sum(len(p) for d in self.documents for p in d.pages)>MAX_CORPUS_TEXT:
            raise ValueError("Corpus limit exceeded.")
        self.chunks=list(itertools.chain.from_iterable(chunk_document(d) for d in self.documents))
        if not 1<=len(self.chunks)<=MAX_CHUNKS:raise ValueError("Chunk limit exceeded.")
        self.vectorizer=TfidfVectorizer(tokenizer=tokens,token_pattern=None,lowercase=False,ngram_range=(1,2),max_features=20000,sublinear_tf=True)
        try:self.matrix=self.vectorizer.fit_transform([c.text for c in self.chunks])
        except ValueError as exc:raise ValueError("No searchable terms in corpus.") from exc
        self.svd=None
        k=min(32,self.matrix.shape[0]-1,self.matrix.shape[1]-1)
        if k>=2:
            self.svd=TruncatedSVD(n_components=k,random_state=42)
            self.latent=normalize(self.svd.fit_transform(self.matrix))
    def retrieve(self,query,top_k=5):
        if not query.strip() or len(query)>2000 or not 1<=top_k<=20:raise ValueError("Invalid query or top_k.")
        q=self.vectorizer.transform([query])
        if not q.nnz:return []
        lexical=(self.matrix@q.T).toarray().ravel()
        scores=lexical.copy()
        if self.svd is not None:
            v=normalize(self.svd.transform(q))[0]
            scores=.75*lexical+.25*np.maximum(0,self.latent@v)
        ranked=sorted(range(len(scores)),key=lambda i:(-scores[i],self.chunks[i].id))
        return [{"score":float(scores[i]),"lexical_score":float(lexical[i]),"citation":cite(self.chunks[i])}
                for i in ranked if lexical[i]>0][:top_k]
    def answer(self,query,top_k=5):
        hits=self.retrieve(query,top_k)
        # Extractive RAG: never fabricate prose or pretend a retrieval score is truth.
        q=set(tokens(query));extracts=[]
        for hit in hits:
            c=next(c for c in self.chunks if c.id==hit["citation"]["chunk_id"])
            sentences=re.split(r"(?<=[.!?])\s+",c.text)
            best=max(sentences,key=lambda s:len(q & set(tokens(s))))
            if q & set(tokens(best)):
                extracts.append(cite(c,best))
        return {"query":query,"mode":"extractive","abstained":not extracts,"evidence":extracts,
                "retrieval":hits,"limitation":"Retrieved excerpts are not verified answers or proof of entailment."}
    def graph(self,limit=25):
        if not 2<=limit<=100:raise ValueError("Invalid graph limit.")
        counts=Counter(t for c in self.chunks for t in set(tokens(c.text)))
        terms={t for t,_ in sorted(counts.items(), key=lambda item:(-item[1],item[0]))[:limit]}
        edges=defaultdict(list)
        for c in self.chunks:
            for a,b in itertools.combinations(sorted(set(tokens(c.text))&terms),2):
                edges[(a,b)].append(c.id)
        return {"nodes":[{"term":t,"chunk_count":counts[t]} for t in sorted(terms)],
                "edges":[{"source":a,"target":b,"weight":len(ids),"chunk_ids":ids}
                         for (a,b),ids in sorted(edges.items(),key=lambda x:(-len(x[1]),x[0]))[:100]],
                "limitation":"Co-occurrence is not a causal or semantic relationship."}
    def contradictions(self):
        # Deliberately narrow explicit direction heuristic; no open-ended claim inference.
        pattern=re.compile(r"\b([a-z][a-z0-9_-]*)(?:\s+)(increases?|decreases?|reduces?|does not increase|does not decrease)\s+([a-z][a-z0-9_-]*)\b",re.I)
        claims=defaultdict(list)
        for c in self.chunks:
            for m in pattern.finditer(c.text):
                a,verb,b=(v.lower() for v in m.groups())
                sign= "not_up" if verb=="does not increase" else "not_down" if verb=="does not decrease" else "up" if verb.startswith("increase") else "down"
                claims[(a,b)].append((sign,c,cite(c,m.group())))
        out=[];seen=set()
        conflicts={frozenset(("up","down")),frozenset(("up","not_up")),frozenset(("down","not_down"))}
        for (a,b),items in sorted(claims.items()):
            for x,y in itertools.combinations(items,2):
                if x[1].document_id==y[1].document_id or frozenset((x[0],y[0])) not in conflicts:continue
                key=(a,b,*sorted([(x[1].document_id,x[0]),(y[1].document_id,y[0])]))
                if key in seen:continue
                seen.add(key);out.append({"subject":a,"object":b,"status":"candidate_only","evidence":[x[2],y[2]]})
                if len(out)>=100:return out
        return out
    def gaps(self,topics):
        results=[]
        for topic in topics:
            q=set(tokens(topic))
            if not q:continue
            sources={c.document_id for c in self.chunks if q<=set(tokens(c.text))}
            results.append({"topic":topic,"documents_with_all_terms":len(sources),"total_documents":len(self.documents),
                            "status":"not_observed_in_corpus" if not sources else "observed",
                            "document_ids":sorted(sources)})
        return {"topics":results,"limitation":"Corpus coverage only; absence is not evidence of a scientific research gap."}
