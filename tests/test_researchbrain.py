import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject,NameObject,DecodedStreamObject
from researchbrain.engine import Corpus,from_text,ingest,chunk_document,cite
from researchbrain.model import generate

class ResearchTests(unittest.TestCase):
    def setUp(self):
        self.a=from_text("Trial A","Treatment increases uptake. Uptake was measured at baseline.")
        self.b=from_text("Trial B","Treatment decreases uptake. Follow-up was short.")
        self.c=from_text("Other","Weather forecasting uses pressure observations.")
        self.corpus=Corpus([self.a,self.b,self.c])
    def test_duplicates(self):
        self.assertEqual(len(Corpus([self.a,self.a]).documents),1)
    def test_retrieval_and_abstention(self):
        r=self.corpus.answer("treatment uptake")
        self.assertFalse(r["abstained"])
        self.assertTrue(all(x["document_id"] in {self.a.id,self.b.id} for x in r["evidence"]))
        self.assertTrue(self.corpus.answer("unfindableterm")["abstained"])
    def test_offsets(self):
        d=from_text("long"," ".join(f"term{i}" for i in range(500)))
        chunks=list(chunk_document(d))
        self.assertGreater(len(chunks),1)
        for c in chunks:
            self.assertEqual(d.pages[c.page-1][c.start:c.end],c.text)
            e=cite(c,c.text.split()[0])
            self.assertEqual(d.pages[0][e["start"]:e["end"]],e["quote"])
        with self.assertRaises(ValueError):cite(chunks[0],"fabricated")
    def test_conflict_is_candidate(self):
        c=self.corpus.contradictions()
        self.assertEqual(len(c),1)
        self.assertEqual(c[0]["status"],"candidate_only")
        self.assertEqual({e["quote"] for e in c[0]["evidence"]},{"Treatment increases uptake","Treatment decreases uptake"})
    def test_negation(self):
        c=Corpus([from_text("A","Drug increases uptake."),from_text("B","Drug does not increase uptake.")])
        self.assertEqual(len(c.contradictions()),1)
    def test_graph_provenance(self):
        g=self.corpus.graph()
        ids={c.id for c in self.corpus.chunks}
        self.assertTrue(g["edges"])
        self.assertTrue(all(set(e["chunk_ids"])<=ids and e["weight"]==len(e["chunk_ids"]) for e in g["edges"]))
        self.assertEqual(g,self.corpus.graph())
    def test_coverage(self):
        r=self.corpus.gaps(["treatment uptake","unknown topic"])
        self.assertEqual(r["topics"][0]["documents_with_all_terms"],2)
        self.assertEqual(r["topics"][1]["status"],"not_observed_in_corpus")
    def test_local_model_quote_verification(self):
        def fake(payload,model):
            e=payload["passages"][0]
            return {"claims":[{"claim":"Candidate summary.","chunk_id":e["chunk_id"],"quote":e["quote"].split(".")[0]}]}
        r=generate(self.corpus,"treatment uptake","mock",fake)
        self.assertEqual(r["mode"],"local_model")
        self.assertEqual(len(r["claims"]),1)
        json.dumps(r,allow_nan=False)
    def test_fabricated_quote_falls_back(self):
        def fake(payload,model):
            return {"claims":[{"claim":"bad","chunk_id":payload["passages"][0]["chunk_id"],"quote":"made up"}]}
        r=generate(self.corpus,"treatment uptake","mock",fake)
        self.assertEqual(r["mode"],"extractive")
        self.assertEqual(r["fallback"],"ValueError")
    def test_text_file(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"paper.md";p.write_text("A research result.",encoding="utf-8")
            self.assertEqual(ingest(p).pages,("A research result.",))
            p=Path(d)/"paper.exe";p.write_bytes(b"unknown")
            with self.assertRaises(ValueError):ingest(p)
    def test_pdf_page_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"test.pdf";w=PdfWriter()
            page=w.add_blank_page(width=200,height=200)
            font=DictionaryObject({NameObject("/Type"):NameObject("/Font"),NameObject("/Subtype"):NameObject("/Type1"),NameObject("/BaseFont"):NameObject("/Helvetica")})
            page[NameObject("/Resources")]=DictionaryObject({NameObject("/Font"):DictionaryObject({NameObject("/F1"):w._add_object(font)})})
            stream=DecodedStreamObject();stream.set_data(b"BT /F1 12 Tf 10 100 Td (Research evidence) Tj ET")
            page[NameObject("/Contents")]=w._add_object(stream)
            with p.open("wb") as f:w.write(f)
            doc=ingest(p);c=Corpus([doc]).answer("evidence")
            self.assertEqual(c["evidence"][0]["page"],1)
            self.assertIn("Research evidence",c["evidence"][0]["quote"])
    def test_limits(self):
        with self.assertRaises(ValueError):Corpus([])
        with self.assertRaises(ValueError):self.corpus.retrieve("x",21)
        with self.assertRaises(ValueError):from_text("empty"," ")
