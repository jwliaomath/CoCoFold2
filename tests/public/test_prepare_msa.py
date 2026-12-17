"""Offline checks for the shared FASTA-to-MSA command. No model or network required."""
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "prepare_msa.py"
spec = importlib.util.spec_from_file_location("prepare_msa", SCRIPT)
msa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(msa)

A = ">query_0\nAC\n"
B = ">query_1\nGGG\n"
# Two hits can have the same description. Only row position pairs the hits.
A_PAIRS = A + ">UniRef100_A1\nAT\n>UniRef100_A1\nA-\n"
B_PAIRS = B + ">UniRef100_B1\nGGA\n>UniRef100_B1\nG-G\n"


def archive(files):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as handle:
        for name, text in files.items():
            data = text.encode()
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            handle.addfile(entry, io.BytesIO(data))
    return stream.getvalue()


def read_chains(path):
    target, = json.loads(path.read_text(encoding="utf-8"))
    return [entry["proteinChain"] for entry in target["sequences"]]


class PrepareMsaTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.fasta = self.root / "input.fasta"
        self.fasta.write_text(">first count=2\nGGG\n>second\nAC\n>third\nGGG\n")
        self.output = self.root / "msa"
        self.pair_blocks = [B_PAIRS, A_PAIRS]  # Service order differs from query order.
        search = patch.object(msa, "fetch_archive", side_effect=self.server)
        self.fetch = search.start()
        self.addCleanup(search.stop)

    def server(self, kind, mode, query):
        if kind == "pair":
            self.assertEqual((mode, query), ("pairgreedy", A + B))
            return archive({"pair.a3m": "\0".join(self.pair_blocks) + "\0"})
        self.assertEqual((kind, mode), ("msa", "env"))
        self.assertIn(query, (A, B))
        hit = "AtA" if query == A else "GG-"
        return archive({"uniref.a3m": query + ">UniRef100_U1\n" + hit + "\n\0",
                        "bfd.mgnify30.metaeuk30.smag30.a3m": query + "\0"})

    def prepare(self, *options):
        msa.main(["--fasta", str(self.fasta), "--name", "example",
                  "--output", str(self.output), *options])

    def test_distinct_queries_preserve_copies_and_pair_rows(self):
        self.prepare("--backend", "colabfold")
        self.assertEqual(self.fetch.call_count, 3)
        g, a, repeat = read_chains(self.output / "input_ready.json")
        self.assertEqual([(c["sequence"], c["count"]) for c in (g, a, repeat)],
                         [("GGG", 2), ("AC", 1), ("GGG", 1)])
        self.assertEqual(g["unpairedMsaPath"], repeat["unpairedMsaPath"])
        self.assertEqual(g["pairedMsaPath"], repeat["pairedMsaPath"])
        for chain, expected in [(a, ["AC", "AT", "A-"]), (g, ["GGG", "GGA", "G-G"])]:
            for field in ("pairedMsaPath", "unpairedMsaPath"):
                self.assertTrue(Path(chain[field]).is_absolute())
                self.assertTrue(Path(chain[field]).is_file())
            lines = Path(chain["pairedMsaPath"]).read_text().splitlines()
            self.assertEqual(lines[1::2], expected)
        self.assertTrue((self.output / "msa_summary.json").is_file())

    def test_homomer_uses_one_search_and_no_pair_job(self):
        self.fasta.write_text(">homomer count=3\nAC\n")
        self.prepare()
        self.assertEqual(self.fetch.call_count, 1)
        chain, = read_chains(self.output / "input_ready.json")
        self.assertEqual(chain["count"], 3)
        self.assertIn("AtA", Path(chain["unpairedMsaPath"]).read_text())

    def test_relocate_and_reuse_without_search(self):
        self.prepare()
        moved = self.output.rename(self.root / "moved")
        source = moved / "input_portable.json"
        self.assertFalse(Path(read_chains(source)[0]["pairedMsaPath"]).is_absolute())
        self.fetch.reset_mock()
        self.fetch.side_effect = AssertionError("Offline reuse attempted a search")
        self.prepare("--existing-msa-json", str(source))
        self.fetch.assert_not_called()
        for chain in read_chains(self.output / "input_ready.json"):
            for field in ("pairedMsaPath", "unpairedMsaPath"):
                path = Path(chain[field])
                self.assertTrue(path.is_file() and path.is_relative_to(moved.resolve()))

    def test_plan_and_output_collision_do_not_search_or_write(self):
        self.prepare("--plan-only")
        self.assertEqual(list(self.root.iterdir()), [self.fasta])
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(list(self.output.iterdir()), [])
        self.fetch.assert_not_called()

    def test_bad_pair_query_id_fails(self):
        self.pair_blocks[0] = B_PAIRS.replace("query_1", "query_9")
        with self.assertRaises((ValueError, RuntimeError)):
            self.prepare()
        self.assertFalse((self.output / "input_ready.json").exists())

    def test_truncated_pair_block_fails(self):
        self.pair_blocks[0] = B + ">UniRef100_B1\nGGA\n"
        with self.assertRaises((ValueError, RuntimeError)):
            self.prepare()
        self.assertFalse((self.output / "input_ready.json").exists())

    def test_zero_inter_chain_hits_fails(self):
        self.pair_blocks = [A, B]
        with self.assertRaisesRegex(ValueError, "No usable"):
            self.prepare()
        self.assertFalse((self.output / "input_ready.json").exists())

    def test_corrupted_row_cannot_be_used(self):
        self.pair_blocks[1] = A_PAIRS.replace("\nAT\n", "\nATT\n")
        with self.assertRaisesRegex(ValueError, "Malformed"):
            self.prepare()
        self.assertFalse((self.output / "input_ready.json").exists())

    def test_reuse_rejects_different_query_and_never_searches(self):
        self.prepare()
        old = self.output
        self.output = self.root / "new"
        self.fetch.reset_mock()
        (old / "0/non_pairing.a3m").write_text(">query\nAT\n")
        with self.assertRaisesRegex(ValueError, "query"):
            self.prepare("--existing-msa-json", str(old / "input_portable.json"))
        self.fetch.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_existing_unpaired_only_is_reported(self):
        self.prepare()
        old = self.output
        self.output = self.root / "reused"
        data = json.loads((old / "input_portable.json").read_text())
        del data[0]["sequences"][1]["proteinChain"]["pairedMsaPath"]
        (old / "missing_pair.json").write_text(json.dumps(data))
        self.fetch.reset_mock()
        self.prepare("--existing-msa-json", str(old / "missing_pair.json"))
        self.fetch.assert_not_called()
        report = json.loads((self.output / "msa_summary.json").read_text(encoding="utf-8"))
        self.assertIn("pairedMsaPath", report["warnings"][0])


class TicketTests(unittest.TestCase):
    def test_poll_and_download(self):
        responses = [{"id": "demo", "status": "PENDING"}, {"status": "COMPLETE"}, b"archive"]
        with patch.object(msa, "_request", side_effect=responses) as request, patch.object(msa.time, "sleep"):
            self.assertEqual(msa.fetch_archive("msa", "env", A), b"archive")
        self.assertEqual([c.args[0] for c in request.call_args_list],
                         ["/ticket/msa", "/ticket/demo", "/result/download/demo"])

    def test_failure_does_not_switch_provider_or_loop(self):
        with patch.object(msa, "_request", return_value={"status": "RATELIMIT"}) as request:
            with self.assertRaisesRegex(RuntimeError, "RATELIMIT"):
                msa.fetch_archive("msa", "env", A)
        request.assert_called_once()


if __name__ == "__main__":
    unittest.main()
