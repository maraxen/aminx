# laser_torch_cpu: torch-side oracle environment

The CPU-torch environment used to produce the PottsMPNN / LASErMPNN parity oracle
dumps (task `260929_potts-laser-xtrax-compose`, spec section 7.1). It is an
**environment spec only**: it is not a uv workspace member and aminx never imports it.

## Provenance

- `pyproject.toml` and `uv.lock` were copied on 2026-11-30 from
  `titanix:/home/solab/projects/aminx-oracles/`, the checkout that produced the sealed
  LASEr dumps. The local `~/projects/aminx-oracles/pyproject.toml` was byte-identical to
  the titanix one.
- `pyproject.toml` sha256 `b554b2c9943c2373ce63ae7e01ecfbe697abd1af88ca6243a8f2649547a1436a`
- `uv.lock` sha256 `92caa95207f47722588d0cba43d92d3d02746e466013cec3bd5d8737b07eb157`
- The `uv.lock` pins more than `pyproject.toml` does; rebuild from the lock, not the pyproject.

## Rebuild

```bash
cd parity/oracle_envs/laser_torch_cpu
uv sync --frozen            # Python 3.11, CPU torch from the pytorch-cpu index
```

Then run `scripts/parity/dump_laser_oracles.py` with this interpreter (`.venv/bin/python`),
and point graded parity runs at it with `LASER_ORACLE_PYTHON` (PottsMPNN runs use
`POTTS_ORACLE_PYTHON` / `--oracle-python`). `AMINX_LASER_ORACLE_DIR` is a different setting:
the directory holding the sealed dumps (on titanix,
`/home/solab/projects/aminx-oracles/dumps/b3_laser_owned`), not the interpreter.

## Not in git

The `.venv` and the sealed oracle dumps stay outside the repository. The dumps are keyed
by their manifest shas.
