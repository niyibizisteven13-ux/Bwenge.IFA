import json
import tempfile
import unittest
from pathlib import Path
from common import approved_rows, validate_splits

def row(q, lang="rw", approved=True):
    return {"question":q,"answer":"test","language":lang,"source":"fixture","rights":"fixture","approved":approved}

class DataTests(unittest.TestCase):
    def read(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"rows.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in rows),encoding="utf8")
            return approved_rows(p)
    def test_unapproved(self):
        with self.assertRaises(ValueError): self.read([row("x",approved=False)])
    def test_duplicate(self):
        with self.assertRaises(ValueError): self.read([row("x"),row(" X ")])
    def test_overlap(self):
        with self.assertRaises(ValueError): validate_splits([row("x")],[row("X")])
    def test_balanced_splits(self):
        validate_splits([row("train"+l,l) for l in ("en","rw","fr")],
                        [row("eval"+l,l) for l in ("en","rw","fr")])
if __name__=="__main__": unittest.main()
