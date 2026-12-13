"""Exercise the CLI using only synthetic Hub metadata."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import hf_weight_shadow


def weight(name, digit):
    return {"rfilename": name, "lfs": {"sha256": digit * 64}}


def revision(commit, single=None, shards=""):
    files = []
    if single is not None:
        files.append(weight("model.safetensors", single))
    if shards:
        for number, digit in enumerate(shards, 1):
            name = f"model-{number:05d}-of-{len(shards):05d}.safetensors"
            files.append(weight(name, digit))
        files.append({"rfilename": "model.safetensors.index.json"})
    return {"sha": commit * 40, "siblings": files}


class CliTests(unittest.TestCase):
    def invoke(self, args, expected, responses):
        def lookup(repo, ref):
            self.assertEqual(repo, "org/demo")
            return responses[ref]

        out, err = io.StringIO(), io.StringIO()
        with patch("hf_weight_shadow.fetch", side_effect=lookup) as fetch:
            with redirect_stdout(out), redirect_stderr(err):
                status = hf_weight_shadow.main([*args, "--json"])
            if not responses:
                fetch.assert_not_called()
        self.assertEqual(status, expected, err.getvalue() or out.getvalue())
        if expected != 2:
            report = json.loads(out.getvalue())
            self.assertIsInstance(report["revisions"], list)
            self.assertIsInstance(report["comparisons"], list)
            return report

    def compare(self, left, right, status, kind=None):
        report = self.invoke(
            ["check", "org/demo", "step1", "step2"], status,
            {"step1": left, "step2": right},
        )
        if kind:
            self.assertEqual(len(report["revisions"]), 2)
            self.assertEqual([row["kind"] for row in report["comparisons"]], [kind])

    def test_demo_runs_offline(self):
        self.invoke(["demo"], 1, {})

    def test_changed_shard_with_unchanged_single(self):
        self.compare(revision("1", "a", "bc"), revision("2", "a", "bd"),
                     1, "SHADOW_RISK")

    def test_shard_multiplicity_matters(self):
        self.compare(revision("1", "a", "bbc"), revision("2", "a", "bcc"),
                     1, "SHADOW_RISK")

    def test_reordered_shards_and_changed_index_metadata(self):
        left, right = revision("1", "a", "bc"), revision("2", "a", "cb")
        left["siblings"][-1]["blobId"] = "e" * 40
        right["siblings"][-1]["blobId"] = "f" * 40
        self.compare(left, right, 1, "REPEATED_BOTH")

    def test_only_single_matches(self):
        for before, after in [("", ""), ("bc", ""), ("", "bc")]:
            with self.subTest(before=before, after=after):
                self.compare(revision("1", "a", before), revision("2", "a", after),
                             1, "REPEATED_SINGLE")

    def test_only_shards_match(self):
        for before, after in [(None, None), ("a", "d"), ("a", None)]:
            with self.subTest(before=before, after=after):
                self.compare(revision("1", before, "bc"), revision("2", after, "bc"),
                             1, "REPEATED_SHARDS")

    def test_two_refs_to_same_commit(self):
        self.compare(revision("1", "a", "bc"), revision("1", "a", "bc"), 0, "ALIAS")

    def test_partial_shard_overlap_is_distinct(self):
        self.compare(revision("1", "a", "bc"), revision("2", "d", "be"), 0, "DISTINCT")

    def test_reject_incomplete_evidence_even_when_single_matches(self):
        for index in [0, 1]:
            for evidence in [{}, {"lfs": {}}, {"lfs": {"sha256": "x" * 64}},
                             {"lfs": {"sha256": "a" * 63}}]:
                with self.subTest(index=index, evidence=evidence):
                    right = revision("2", "a", "bc")
                    file = right["siblings"][index]
                    del file["lfs"]
                    file.update(evidence)
                    self.compare(revision("1", "a", "bc"), right, 2)

    def test_reject_missing_shard_or_index(self):
        for index in [1, 2, 3]:
            right = revision("2", "a", "bc")
            with self.subTest(missing=right["siblings"].pop(index)["rfilename"]):
                self.compare(revision("1", "a", "bc"), right, 2)

    def test_reject_unsupported_layout(self):
        right = revision("2")
        right["siblings"].append(weight("adapter_model.safetensors", "a"))
        self.compare(revision("1", "a"), right, 2)

    def test_reject_disjoint_layouts(self):
        self.compare(revision("1", "a"), revision("2", shards="ab"), 2)

    def test_reject_duplicate_refs(self):
        self.invoke(["check", "org/demo", "step1", "step1"], 2,
                    {"step1": revision("1", "a")})


if __name__ == "__main__":
    unittest.main()
