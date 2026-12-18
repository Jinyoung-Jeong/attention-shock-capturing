# Publication checklist

The list covers release v0.3.3 of the [study data and code](study/README.md). Passing these checks does not replace reproduction by an outside user.

## Release v0.3.3

- [x] Run `python -I -B study/verify.py`: SHA-256 of every file listed in `MANIFEST.sha256` and the eight data checks (one documented last-decimal note, Table XX).
- [x] Run `python -I -B study/history/replay.py --all` on the CPU: 36 histories with identical failure masks.
- [x] Run `python -m pytest` and `python scripts/smoke_test.py` in a fresh environment.
- [x] Run `python -I -B study/metrology/check_windows.py --refit-motion` to completion in a fresh environment: all acceptance decisions agree.
- [x] Run `python -I -B study/response/replay_controls.py --archive …/reported_checkpoints.zip` with the released checkpoints: Full and trained Uniform agree with the archive; the MLP spread is as documented.
- [x] Regenerate `MANIFEST.sha256` after every change to the repository.
- [x] Check every relative link and anchor in the Markdown and HTML documents.
- [x] State the reuse terms: MIT for the code, CC BY 4.0 for the data and checkpoints (`LICENSE-DATA.md`).
- [ ] Add the article reference and DOI to `CITATION.cff` and the README after publication.

Do not add manuscript Word files, tracked changes, internal comments, draft
notes, server logs, or machine-specific paths.
