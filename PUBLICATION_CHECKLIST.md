# Publication checklist

The first list covers the benchmark release v0.1.0 and the second the [interaction study](study/README.md) release v0.2.0. Passing these checks does not replace reproduction by an outside user.

## Benchmark v0.1.0

- [x] Set the repository URL in `CITATION.cff`.
- [x] Include the MIT license and preserve the original copyright notice.
- [ ] Confirm the final paper citation metadata after acceptance.
- [x] Upload the ZIPs and both `.part` files in `release_assets/`; do not upload the locally reassembled ZIP.
- [x] Include `release_assets/SHA256SUMS.txt` in the release record.
- [x] Run `python scripts/smoke_test.py` from a fresh GitHub clone.
- [x] Run `python -m pytest` in the public environment (21 tests passed).
- [x] Run `python scripts/validate_classical_convergence.py --check`.
- [x] Preserve the documented distinction between the two ENO implementations when citing or reusing their results.
- [x] Repeat the secret, personal-path, manuscript-file, and checksum audits.

Release checks completed on 2026-09-12. Repeat execution and integrity checks
when changing code or release assets. Update citation metadata when the paper
identifier is available.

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
