# hf-weight-shadow

Before you run a checkpoint sweep, check whether two training steps share the same `model.safetensors`. A loader that picks that file at both steps will read the same weights twice, even if the numbered shards changed.

`hf-weight-shadow` compares the LFS SHA-256 hashes listed by the public Hugging Face Hub. It runs on Python 3.10+ with no runtime dependencies. It never downloads weights or runs model code.

## Try it

With [uv](https://docs.astral.sh/uv/) and Git installed, run this synthetic example. Installation needs network access. The demo itself runs offline and deliberately exits **1**.

```sh
uvx --from git+https://github.com/ByungwoongYoo/hf-weight-shadow.git@v0.1.0 hf-weight-shadow demo
```

```text
Offline demo (synthetic metadata)
step1 @ 111111111111  single=aaaaaaaaaaaa  shards=2
step2 @ 222222222222  single=aaaaaaaaaaaa  shards=2
SHADOW_RISK  step1 vs step2  single=same  shards=different
Check which files your loader selects before comparing these revisions.
```

For repeated use, install in a virtual environment.

```sh
python -m pip install git+https://github.com/ByungwoongYoo/hf-weight-shadow.git@v0.1.0
hf-weight-shadow check EleutherAI/pythia-2.8b step1000 step2000 main
```

## A real checkpoint pair

[Pythia issue #207](https://github.com/EleutherAI/pythia/issues/207) describes the risk of loading the same weights across training steps. These two commits let you reproduce the file comparison even if the branches move.

```sh
hf-weight-shadow check EleutherAI/pythia-2.8b cc81f94ea2acd24862163f15126427b85b98caac 7378edcedb6f1a8fa81e0cf3b116d7d0dd962258 --json
```

The Hub listed the same single-file hash (`ab496f1c3fd7…`) at [step1000](https://huggingface.co/EleutherAI/pythia-2.8b/tree/cc81f94ea2acd24862163f15126427b85b98caac) and [step2000](https://huggingface.co/EleutherAI/pythia-2.8b/tree/7378edcedb6f1a8fa81e0cf3b116d7d0dd962258). Both shard hashes changed. That combination triggers `SHADOW_RISK`.

If you see this warning, check your loader's file selection and the publisher's checkpoint history. Record the commit and selected files with your results. File hashes alone cannot tell you which export is correct. Repacking the same tensors can change a hash.

## Reading the report

`check OWNER/MODEL REF REF [REF ...]` accepts 2 to 12 unique branch names, tags or commit IDs. Use simple ASCII names for refs. It sends the model ID and each ref to huggingface.co without a token. Use public names only. The command compares every pair. Text shows 12-character prefixes. Add `--json` for full commit IDs and per-file hashes. A null comparison field means the pair lacks that shared layout.

| Result | What the Hub metadata shows | Exit |
| --- | --- | --- |
| `SHADOW_RISK` | Same single file, different shard hashes | 1 |
| `REPEATED_SINGLE` | Same single file, shards unavailable on at least one side | 1 |
| `REPEATED_SHARDS` | Same collection of shard hashes, single file different or unavailable | 1 |
| `REPEATED_BOTH` | Both layouts repeat across commits | 1 |
| `ALIAS` | Both names resolve to one commit | 0 |
| `DISTINCT` | Every shared layout differs as a whole | 0 |

Any warning gives the run exit code 1. A documentation-only commit can legitimately repeat weights. Exit 2 means the comparison could not finish, including when any pair lacks a shared layout, metadata is incomplete or the Hub request fails. The command discards partial comparisons.

## Scope and tests

The checker recognizes root-level `model.safetensors` and complete five-digit sets such as `model-00001-of-00002.safetensors` alongside `model.safetensors.index.json`. It compares sorted lists of shard hashes, counting duplicates and ignoring order. It checks that the index exists without reading its contents. It skips subfolders, adapters, custom filenames and other formats. Each metadata response is limited to 8 MiB.

From a source checkout, run the offline tests with `python -m unittest discover -s tests`.

[MIT license](LICENSE)
