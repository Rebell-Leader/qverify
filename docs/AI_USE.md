# AI use

qverify was built by one developer directing AI coding assistants. This page lists which tools did what and how their work was checked, as the hackathon's rules ask.

## Tools and roles

| Tool | Role |
| --- | --- |
| Claude Code (Anthropic; Claude Opus and Fable models) | Primary engineer: research, the design of each experiment, all code in this repository, the codelab, the documentation and the demo video's script and assembly |
| OpenAI Codex CLI | Blind reviewer of ideas, protocols, code and the codelab; submission-readiness audit |
| Google Antigravity CLI (Gemini) | Second blind reviewer, in parallel with Codex; submission-readiness audit |
| ElevenLabs text-to-speech | The demo video's voice-over, generated from a human-approved script |

## How the work was organized

**The human decided; the assistants proposed and checked.** The developer chose the project, approved every download and every protocol before it ran, and decided what to do with each review. The assistants never selected the idea on their own.

**Pre-registered kill tests.** Each candidate project had its pass/fail criteria written down before its code existed, with a rule that a failed test stops the idea. Two earlier candidates failed their tests on the QNX target and were dropped. qverify is the third candidate, and it passed. This kept the project honest about what works: the criteria couldn't be bent to fit the result, and when a reviewer round caught an attempt to soften one, the original criterion was run as written.

**Blind cross-provider review after every stage.** Claude wrote; Codex and Antigravity then reviewed the stage's code, results and documentation independently, without seeing each other's review. There were nine such rounds during development, and a final round by Codex alone on the public tree. Each factual claim in a review was checked against the source or the target before anything changed, because reviewers were sometimes wrong. Examples of what the reviews changed in qverify:

- The public CLI and its exit codes were initially untested; the acceptance test now runs through the CLI.
- Provenance was tightened from "the library name is in the manifest" to "the bytes hashed on the target equal the manifest".
- The license check gained a real SPDX expression evaluator after a reviewer showed a malformed expression passing.
- A claim in the notes that the image shipped a different C++ runtime version was withdrawn after the target's own package database showed the same upstream version in another package revision. qverify now asks that database first.
- The codelab's offline install wasn't reproducible; it now ships a pinned package list with checksums.
- The final round found that the codelab told readers to log in as root, which the stock Quick Start image refuses. The steps now use the image's default user and `sudo`, and were rerun that way on an unmodified image.
- The same round led to the stricter quantized-execution rule for named nodes, a non-zero exit code for the standalone `verify`, and a store setup that refuses packages without a pinned checksum.

**Negative results were kept.** A planned real-time coexistence gate failed its pre-registered milestone, because the baseline it was meant to improve on never misbehaved in the test setup. It was removed from the submission's claims and from this repository.

## Verification

- Every claim in the README and the codelab about behaviour on QNX comes from a run on a QNX 8.0 guest, most recently a clean-room pass on 2026-12-08: a new Python environment, a freshly downloaded package store, a freshly prepared guest disk, a rebuilt runner, then `make demo`.
- The host-side logic has unit tests on synthetic fixtures (`make qverify-test`).
- The codelab's host and target steps were executed verbatim from scripts on clean guests, with the offline install. On 2026-12-08 the networked `apk add` was run on a guest with internet access, and the target steps were rerun as the default user on an unmodified Quick Start image. The Raspberry Pi 5 notes were not run, because no board was available; the codelab says so.

## What AI did not do

No AI system runs inside qverify. Its verdicts are deterministic: they come from the loader trace, hashes, the kernel profile and package metadata.
