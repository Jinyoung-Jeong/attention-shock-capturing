# Publication checklist

The list covers the [interaction study](study/README.md) release v0.2.0. Passing these checks does not replace reproduction by an outside user.

## Interaction study v0.2.0

- [x] Run `python -I -B study/verify.py`: SHA-256 of every file and the eight data checks (one documented last-decimal note, Table XX).
- [x] Run `python -I -B study/history/replay.py --all` on the CPU: 36 histories with identical failure masks.
- [x] Run `python -m pytest` and `python scripts/smoke_test.py` in a fresh environment.
- [x] Run `python -I -B study/metrology/check_windows.py --refit-motion` to completion in a fresh environment: all acceptance decisions agree.
- [x] Regenerate `MANIFEST.sha256` after every change to the repository.
- [x] Check every relative link and anchor in the Markdown and HTML documents.
- [x] State the reuse terms: MIT for the code, CC BY 4.0 for the data and checkpoints (`LICENSE-DATA.md`).
- [ ] Add the journal reference and DOI to `CITATION.cff` and the README after publication.

Do not add manuscript Word files, tracked revisions, internal comments, review
documents, server logs, or machine-specific paths.
