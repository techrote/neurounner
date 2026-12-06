# The Shift That Kept Turning

*One continuous fictional recollection told by Sprocket. Not historical Sprocket canon.*

[**Read the story**](https://github.com/techrote/neurounner/blob/ad5075efe10321f70c7ab0f06937924c71b00709/datasets/story-001-v2/compiled/story.md) · 3,057 words

A brownout sends Sprocket and an unnamed companion across the boundary into a shuttered autofactory. A sorting line starts moving again. What follows is a failed rescue, a costly improvisation, and a remembered sound that never comes.

Content note: industrial injury and an unsuccessful rescue.

## Which version should I use?

Use [the accepted reader text](https://github.com/techrote/neurounner/blob/ad5075efe10321f70c7ab0f06937924c71b00709/datasets/story-001-v2/compiled/story.md), unchanged. The [3,322-word provider draft](https://github.com/techrote/neurounner/blob/ad5075efe10321f70c7ab0f06937924c71b00709/datasets/story-001-v2/compiled/story-pre-semantic-audit.md) is evidence, not an alternate ending. [The older local-model archive](https://github.com/techrote/neurounner/blob/ad5075efe10321f70c7ab0f06937924c71b00709/datasets/story-001/manifest.json) is superseded. Neither should be mixed into the accepted story. References below may spoil the ending.

## Independent readback (2026-12-06)

Reviewed pinned main commit `ad5075efe10321f70c7ab0f06937924c71b00709`. The story implementation [PR #44](https://github.com/techrote/neurounner/pull/44) is already merged to main; this handoff does not change the story or close [issue #43](https://github.com/techrote/neurounner/issues/43).

| Check | Result |
|---|---|
| Accepted story SHA-256 | `e9f010b40d81ab55e0a65c2b331284e5245c272f4142e4bb9558f467135d570f` |
| Provider draft SHA-256 | `3101cd115384d69282cbdd30e23a230f591080c5b64775befb92b21904b6aaea` |
| [Archive manifest](https://github.com/techrote/neurounner/blob/ad5075efe10321f70c7ab0f06937924c71b00709/datasets/story-001-v2/manifest.json) and [inventory](https://github.com/techrote/neurounner/blob/ad5075efe10321f70c7ab0f06937924c71b00709/datasets/story-001-v2/provenance/hashes.sha256) | 108/108 listed paths fetched and SHA-256 matched |
| [Original inputs](https://github.com/techrote/neurounner/blob/ad5075efe10321f70c7ab0f06937924c71b00709/datasets/story-001-v2/provenance/source-artifacts.json) | 5/5 external input paths matched byte length and SHA-256 |
| [Production workflow](https://github.com/techrote/neurounner/actions/runs/40247262042) | Recorded jobs `preflight`, `produce` and `promote` all successful |
| [Recorded correction](https://github.com/techrote/neurounner/blob/ad5075efe10321f70c7ab0f06937924c71b00709/datasets/story-001-v2/provenance/post-qualification-audit.json) | The three paragraphs each occur exactly once in the draft; deleting them reproduces the accepted bytes with no added prose |
| Word count and standalone `I` | 3,057 and 64 (2.094%); draft 3,322 and 66 |
| Repetition | No exact duplicate paragraphs or variant separators. Independent word-set Jaccard scan: 3 draft pairs and 0 accepted pairs at ≥0.28. |

The readback sees one ordered incident: approach through the city-zone, entry, reactivated line, failed rescue, improvised interruption, and return. The narrator observes the machinery rather than explaining it from outside their point of view. The companion stays unnamed. The feared loss remains unresolved and the expected whistle is absent. The recurring sensory cues survive without replaying the same rescue.

The workflow record and exact archives establish what was requested, produced and retained, **not** a pinned remote-model checkpoint or reproducible fresh generation. NVIDIA’s backend identity remains unpinned. This readback did not call a model, repair the narrative, or replace the prior independent review.

## Reproduce the byte and count checks

From a Neurounner clone that has the pinned commit, run this Python 3 standard-library snippet. It reads Git blobs directly so checkout newline conversion does not affect the result. No network or API credentials are needed once the commit is present.

```python
import hashlib
import json
import re
import subprocess

ref = "ad5075efe10321f70c7ab0f06937924c71b00709"
root = "datasets/story-001-v2/"

def blob(path):
    return subprocess.check_output(["git", "show", f"{ref}:{path}"])

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

rows = blob(root + "provenance/hashes.sha256").decode().splitlines()
assert len(rows) == 108, len(rows)
for line in rows:
    want, path = line.split("  ", 1)
    assert sha(blob(root + path)) == want, path

origin = json.loads(blob(root + "provenance/source-artifacts.json"))
assert len(origin["source_hashes"]) == 5
for row in origin["source_hashes"].values():
    raw = blob(row["path"])
    assert (len(raw), sha(raw)) == (row["bytes"], row["sha256"]), row["path"]

manifest = json.loads(blob(root + "manifest.json"))
audit = json.loads(blob(root + "provenance/post-qualification-audit.json"))
pre = blob(root + "compiled/story-pre-semantic-audit.md")
post = blob(root + "compiled/story.md")
assert sha(pre) == manifest["provider_pre_audit_story_sha256"]
assert sha(post) == manifest["final_story_sha256"]
deleted = audit["correction"]["removed_paragraphs"]
assert len(deleted) == len(set(deleted)) == 3
for paragraph in deleted:
    framed = (paragraph + "\n\n").encode()
    assert pre.count(framed) == 1
    pre = pre.replace(framed, b"", 1)
assert pre == post
story = post.decode("utf-8")
assert len(re.findall(r"\b[\w'’-]+\b", story, re.ASCII)) == 3057
assert len(re.findall(r"\bI\b", story, re.ASCII)) == 64
print("PASS: 108 archive entries, 5 input objects, exact deletion, accepted counts")
```
