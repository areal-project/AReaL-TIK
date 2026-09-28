# Packaged experimental evidence

`records.tar.gz` contains 249 JSON and text records for snapshot validation and
the performance figure. REF1, REF2 and REF3 identify the three GPU profiles.
CUDA changes are limited to comments, diagnostics and binding descriptions. Test outcomes and timing values come from the original runs. The
published copies have not been measured again.

The index uses packaged SHA-256 digests as keys. For each changed record or CUDA
snapshot, `original_sha256` identifies the pre-alias bytes. The index also records
`original_archive_sha256`. Original locations use public labels. Evidence source
digests and figure CSV source digests refer to the code used during measurement.
Each validation file distinguishes `measured_source_sha256` from the packaged
`sha256`. The build config always pins the packaged source. Verification can check
packaged bytes and cross-references. Checking the original digests requires the
separately retained originals.

Run from the repository root:

```sh
python tools/verify_archive.py
python tools/verify_archive.py --evidence <record_sha256>
```

The first command verifies source hashes, the evidence archive and every record,
the selected-source timing grids, and all six figure aggregates. The second
prints a single packaged record for inspection. No GPU is needed.

The records establish the scope of the historical checks; they are not fresh release
audits and do not imply that every snapshot passed today's expanded suite.
