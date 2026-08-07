# Open-source release checklist

The code and documentation have been cleaned for public use, but the following
maintainer decisions cannot be inferred from the repository and must be completed
before creating a public release.

- [ ] Add the complete project license as `LICENSE`. Because modified AGPL-3.0
      Ultralytics source is bundled, confirm license compatibility before choosing it.
- [ ] Replace the provisional citation with the final paper metadata.
- [ ] Confirm that `asset/MISA.png` is owned by the authors or licensed for redistribution.
- [ ] Confirm that the two model YAML files contain only original or redistributable work.
- [ ] Document the exact dataset versions/splits and how users obtain them.
- [ ] Publish checksums and download instructions for any released pretrained weights.
- [ ] Run a clean-environment installation and the RTPG (`AMSD.py`) smoke test on Linux and Windows.
- [ ] Review the full Git history for previously committed credentials, datasets, weights,
      personal paths, or material that should not remain public.

Do not mark a GitHub release as final until every applicable item is resolved.
