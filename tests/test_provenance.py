"""Model-free regression checks for the reference implementation."""
import copy
import json
import unittest
from pathlib import Path

from anchor import verify_anchored
from corpus import generate_corpus
from pipeline import VIPBioPipeline
from vip_bio import verify_receipt
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.cards = [card.to_dict() for card in generate_corpus()]
        self.pipe = VIPBioPipeline(self.cards)
        self.query = "What is the primary target of BTX-4000?"
        self.result = self.pipe.answer(self.query, k=4)

    def verify(self, **overrides):
        args = dict(query=self.query, answer=self.result.answer,
                    records=self.cards, corpus=self.cards)
        args.update(overrides)
        return verify_receipt(self.result.receipt, self.pipe.public_key(), **args)

    def test_reference_corpus(self):
        path = Path(__file__).resolve().parents[1] / "corpus.jsonl"
        with path.open(encoding="utf-8") as file:
            self.assertEqual(self.cards, [json.loads(line) for line in file])

    def test_complete_receipt(self):
        checks = self.verify()
        self.assertTrue(all(checks.values()), checks)
        self.assertEqual(
            [(source["doc_id"], source["version"]) for source in self.result.receipt.sources],
            [(card.doc_id, card.version) for card in self.result.retrieved],
        )

    def test_query_and_answer_tampering(self):
        self.assertFalse(self.verify(query=self.query + " changed")["ok"])
        self.assertFalse(self.verify(answer=self.result.answer + " changed")["ok"])

    def test_source_and_corpus_tampering(self):
        edited = copy.deepcopy(self.cards)
        cited = self.result.receipt.sources[0]["doc_id"]
        next(card for card in edited if card["doc_id"] == cited)["text"] += " changed"
        checks = self.verify(records=edited, corpus=edited)
        self.assertFalse(checks["sources_intact"])
        self.assertFalse(checks["snapshot_match"])
        self.assertFalse(checks["ok"])

    def test_receipt_tampering_and_wrong_key(self):
        receipt = copy.deepcopy(self.result.receipt)
        receipt.model_id = "modified"
        self.assertFalse(verify_receipt(receipt, self.pipe.public_key())["signature"])
        wrong_key = Ed25519PrivateKey.generate().public_key()
        self.assertFalse(verify_receipt(self.result.receipt, wrong_key)["signature"])

    def test_anchor_checkpoint_detects_rewrite_and_truncation(self):
        self.pipe.answer("What is the primary target of BTX-4001?")
        entries = self.pipe.anchor.export()
        checkpoint = self.pipe.anchor.checkpoint().to_dict()
        key = self.pipe.anchor.public_key()
        receipt = self.result.receipt.to_dict()
        self.assertTrue(verify_anchored(receipt, entries, checkpoint, key)["ok"])
        edited = copy.deepcopy(entries)
        edited[0]["receipt_sha256"] = "0" * 64
        self.assertFalse(verify_anchored(receipt, edited, checkpoint, key)["ok"])
        self.assertFalse(verify_anchored(receipt, entries[:-1], checkpoint, key)["ok"])

    def test_optional_checks_reported_as_unchecked(self):
        checks = verify_receipt(self.result.receipt, self.pipe.public_key())
        self.assertTrue(checks["signature"])
        for name in ("query_match", "answer_match", "sources_intact", "snapshot_match"):
            self.assertIsNone(checks[name])


if __name__ == "__main__":
    unittest.main()
