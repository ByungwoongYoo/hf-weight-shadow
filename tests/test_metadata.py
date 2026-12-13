"""Transport and evidence boundaries. These tests do not use a network."""

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
from urllib.error import HTTPError

import hf_weight_shadow as tool


class MetadataTests(unittest.TestCase):
    def test_only_request_metadata_with_escaped_ref(self):
        with patch.object(tool, "build_opener") as opener:
            call = opener.return_value.open
            call.return_value = io.BytesIO(b'{"siblings":[]}')
            self.assertEqual(tool.fetch("org/demo", "refs/pr/3"), {"siblings": []})
            request = call.call_args.args[0]
            self.assertEqual(request.full_url,
                             "https://huggingface.co/api/models/org/demo/revision/refs%2Fpr%2F3?blobs=true")
            self.assertEqual(request.get_method(), "GET")
            self.assertIsNone(request.get_header("Authorization"))
            self.assertIs(opener.call_args.args[0], tool.NoRedirect)
            self.assertEqual(call.call_count, 1)

    def test_invalid_and_oversize_responses(self):
        with patch.object(tool, "build_opener") as opener:
            for body in [b"error", b"{}" + b" " * tool.LIMIT]:
                opener.return_value.open.return_value = io.BytesIO(body)
                with self.assertRaises(ValueError):
                    tool.fetch("org/demo", "v1")

    def test_hub_error(self):
        with patch.object(tool, "build_opener") as opener:
            opener.return_value.open.side_effect = HTTPError("url", 404, "", {}, None)
            with self.assertRaisesRegex(ValueError, "404"):
                tool.fetch("org/demo", "v1")
            opener.return_value.open.side_effect = TimeoutError()
            with self.assertRaisesRegex(ValueError, "metadata"):
                tool.fetch("org/demo", "v1")

    def test_bad_repo_ref_and_counts_never_make_a_request(self):
        with patch.object(tool, "fetch") as fetch:
            for repo, refs in [("org/demo", ["a", "../b"]), ("http://site", ["a", "b"]),
                               ("org/demo", ["v1"]), ("org/demo", ["a", "b?x"]),
                               ("org/demo", [str(i) for i in range(13)])]:
                with self.assertRaises(ValueError):
                    tool.check(repo, refs)
            fetch.assert_not_called()

    def test_bad_metadata_and_mismatched_commit(self):
        for body in [[], {}, {"sha": "2" * 40, "siblings": []},
                     {"sha": "1" * 40, "siblings": [None]}]:
            with self.assertRaises(ValueError):
                tool.inspect_revision("1" * 40, body)

    def test_no_duplicate_files_or_broken_numbering(self):
        for names in [[tool.SINGLE] * 2, ["model-00000-of-00001.safetensors"],
                      ["model-00001-of-00002.safetensors", "model-00002-of-00003.safetensors"]]:
            files = [{"rfilename": name, "lfs": {"sha256": "1" * 64}} for name in names]
            if names[0] != tool.SINGLE:
                files.append({"rfilename": tool.INDEX})
            with self.assertRaises(ValueError):
                tool.inspect_revision("v1", {"sha": "1" * 40, "siblings": files})

    def test_three_way_comparison_and_inconsistent_alias(self):
        a, b = tool.demo()
        c = dict(b, ref="main", commit="3" * 40, single="c" * 64, shards={})
        args = ["check", "org/demo", "step1", "step2", "main", "--json"]
        for last, expected in [(c, 1), (dict(c, commit=a["commit"]), 2)]:
            stream = io.StringIO()
            with patch.object(tool, "check", return_value=[a, b, last]), redirect_stdout(stream):
                self.assertEqual(tool.main(args), expected)
            report = json.loads(stream.getvalue())
            if expected == 1:
                self.assertEqual([p["kind"] for p in report["comparisons"]],
                                 ["SHADOW_RISK", "DISTINCT", "DISTINCT"])
            else:
                self.assertIn("error", report)
                self.assertNotIn("comparisons", report)


if __name__ == "__main__":
    unittest.main()
