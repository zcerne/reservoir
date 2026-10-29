# `sync_data_structure`

`scripts/sync_data_structure.py` — mirrors the `data/` **folder tree** into git
and writes a manifest of generated datasets, so any checkout shows what exists
on the compute mount without committing the heavy `.npz`.

1. Writes `.gitkeep` into every subdirectory of `--repo-data` that exists under
   `--data-root` (`*.parts` directories are skipped), so the empty tree is versioned.
2. Writes `<repo-data>/GENERATED.md`: one `### \`<relative dir>/\`` section per
   directory that contains data files, each file listed as `✓ name (size)`, and
   each `*.parts` directory summarized as a part-file count.

`.gitkeep` and `GENERATED.md` are whitelisted in `.gitignore`; commit them afterwards.

## Command line

```bash
python scripts/sync_data_structure.py \
    --data-root /home/ziga/Orion/resevoir/data \
    --repo-data /home/ziga/Nextcloud/Doktorski/Projects/Reservoir/gitcode/data
```

| flag | default | meaning |
|---|---|---|
| `--data-root` | required | directory to scan (e.g. the Orion mount) |
| `--repo-data` | required | repo `data/` to write into |
| `--keep-ext` | `.npz,.png,.pt` | extensions listed in the manifest |

Prints the number of `.gitkeep` files and data directories.

## Functions

| function | signature | what it does |
|---|---|---|
| `_human` | `_human(n) -> str` | size as `123B`, `1.2K`, `3.4M`, `5.6G` (1024-based) |
| `_sz` | `_sz(p) -> int` | file size, 0 on `OSError` |
| `main` | `main()` | the two passes |

!!! note
    Directory creation follows the scanned tree exactly; nothing is ever
    deleted from `--repo-data`, so directories removed on the data root keep
    their `.gitkeep`.
