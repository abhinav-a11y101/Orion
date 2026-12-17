import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

from orion_state import ConversationStore
from orion_engine import select_mode,resolve_model,Engine
from orion_research import document_context,relevant_memory,web_search
from training.make_dataset import build
import orion_app as app

class Orion13Tests(unittest.TestCase):
    def test_saved_chats(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"chats.sqlite3"
            first=ConversationStore(path)
            ident=first.new()
            first.save(ident,[{"role":"user","content":"Explore the solar system"},{"role":"assistant","content":"The planets orbit the Sun."}])
            second=ConversationStore(path)
            self.assertEqual(second.load(ident)[0]["role"],"user")
            self.assertEqual(second.list("solar")[0][1],ident)
            second.rename(ident,"Space")
            self.assertEqual(second.list()[0][0],"Space")
            second.delete(ident)
            self.assertEqual(second.load(ident),[])
    def test_modes(self):
        self.assertEqual(select_mode("Hello"),"Fast")
        self.assertEqual(select_mode("Prove the theorem"),"Deep")
        self.assertEqual(select_mode("Hello","Balanced"),"Balanced")
    def test_model_traversal_refused(self):
        with self.assertRaises(ValueError):
            resolve_model("../outside.gguf")
    def test_memory_relevance(self):
        self.assertEqual(relevant_memory("solar panels",["I like solar panels","My favourite sport is tennis"]),["I like solar panels"])
    def test_research_citation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"report.txt"
            p.write_text("Solar cells convert sunlight into electricity.",encoding="utf-8")
            result,method=document_context("solar sunlight",[p])
            self.assertIn("[1] report.txt (passage 1)",result)
            self.assertIn("electricity",result)
            self.assertEqual(method,"Keyword retrieval")
    def test_semantic_retrieval(self):
        class MockEmbedder:
            def encode(self,texts,normalize_embeddings=True):
                return np.array([[1.,0.],[1.,0.]])
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"report.txt"
            p.write_text("Photovoltaics create electricity.",encoding="utf-8")
            result,method=document_context("solar energy",[p],MockEmbedder())
            self.assertIn("Photovoltaics",result)
            self.assertEqual(method,"Semantic retrieval")
    def test_automatic_skill(self):
        self.assertEqual(app.route_skill("Explain gravity")[0].command,"/explain")
        self.assertIsNone(app.route_skill("Explain gravity",automatic=False)[0])
        self.assertEqual(app.route_skill("/humanise text")[0].command,"/humanize")
    def test_web_opt_in_provider(self):
        mock=SimpleNamespace(raise_for_status=lambda:None,json=lambda:{"web":{"results":[{"title":"Reference","url":"https://example.org/reference","description":"A snippet"}]}})
        with patch("orion_research.requests.get",return_value=mock) as req:
            rows,provider=web_search("solar cells",key="test-key")
            self.assertEqual(provider,"Brave Search")
            self.assertEqual(req.call_args.kwargs["params"]["safesearch"],"strict")
            self.assertEqual(rows[0][1],"https://example.org/reference")
    def test_dataset_splits(self):
        train,val=build()
        self.assertGreater(len(train),100)
        self.assertFalse(set(r["family"] for r in train)&set(r["family"] for r in val))
        self.assertEqual(len({r["messages"][1]["content"] for r in train}),len(train))
    def test_syntax_workspace(self):
        self.assertIn("valid",app.validate_code("print(2 + 2)"))
        self.assertIn("Syntax error",app.validate_code("def broken("))
    def test_no_web_without_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(app,"STORE",ConversationStore(Path(tmp)/"db.sqlite3")),patch.object(app,"web_context") as web:
            frames=list(app.send({"text":"/web example","files":[]},[],[],None,None,None,None,"Auto",True,False,True,False,False))
            self.assertIn("Enable web research",frames[-1][0][-1]["content"])
            web.assert_not_called()
    def test_chat_stream_saved(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(app,"STORE",ConversationStore(Path(tmp)/"db.sqlite3")),patch.object(app.ENGINE,"load"),patch.object(app.core,"stream_reply",return_value=iter([("answer","4")])):
            frames=list(app.send({"text":"2 + 2?","files":[]},[],[],None,None,"dummy.gguf",None,"Fast",True,False,True,False,False))
            chat,history,ident,*_=frames[-1]
            self.assertEqual(chat[-1]["content"],"4")
            self.assertEqual(app.STORE.load(ident)[-1]["content"],"4")

if __name__=="__main__":unittest.main()
