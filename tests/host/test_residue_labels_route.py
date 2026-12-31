"""``(chain, residue)`` labels name the file's residues on every route, whatever the positions."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import numpy as np
import pytest

from aminx.model.mpnn import Aminx

FAB = str(Path(__file__).parents[1] / "data" / "insertion_numbering" / "nanobody_5fwo.pdb")
LABELS = [((0, 60), (0, 90))]
ROWS = [60, 93]  # the rows of residues 60 and 90, which insertion codes push apart


def _tied(groups: np.ndarray) -> list[int]:
  groups = np.asarray(groups).reshape(-1)
  values, counts = np.unique(groups, return_counts=True)
  return np.flatnonzero(np.isin(groups, values[counts > 1])).tolist()


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> list[list[int]]:
  """Every tie map a route resolves, as the list of rows it ties."""
  from aminx.host import prep
  from aminx.utils import autoregression

  model = Aminx(
    node_features=16, edge_features=16, hidden_features=16, num_encoder_layers=1,
    num_decoder_layers=1, k_neighbors=8, key=jax.random.PRNGKey(0),
  )
  monkeypatch.setattr(prep, "load_model", lambda *_a, **_k: model)
  calls: list[list[int]] = []
  real = autoregression.resolve_tie_groups

  def spy(*args: object, **kwargs: object):  # noqa: ANN202
    result = real(*args, **kwargs)
    calls.append(_tied(result))
    return result

  monkeypatch.setattr(autoregression, "resolve_tie_groups", spy)
  return calls


@pytest.mark.parametrize("numbering", [None, "ligandmpnn", "pdb_number"])
@pytest.mark.parametrize("bucket", [False, True])
def test_sample_ties_the_labelled_residues(
  seen: list[list[int]], numbering: str | None, bucket: bool,
) -> None:
  from aminx.host.runner import sample

  result = sample(
    inputs=FAB, tied_positions=LABELS, residue_numbering=numbering, num_samples=4,
    temperature=1.0, length_bucketing=bucket,
  )
  assert seen
  assert all(rows == ROWS for rows in seen), seen
  sequences = np.asarray(result["sequences"]).reshape(4, -1)
  assert np.array_equal(sequences[:, ROWS[0]], sequences[:, ROWS[1]])


@pytest.mark.parametrize("numbering", [None, "pdb_number"])
def test_multi_order_score_ties_the_labelled_residues(
  seen: list[list[int]], numbering: str | None,
) -> None:
  from aminx.host.runner import score

  score(
    inputs=FAB, sequences_to_score=["A" * 128], tied_positions=LABELS,
    residue_numbering=numbering, multi_order_num_orders=2,
  )
  assert seen
  assert all(rows == ROWS for rows in seen), seen


def test_a_partial_record_without_the_printed_numbers_is_refused() -> None:
  from types import SimpleNamespace

  from aminx.run.specs import SamplingSpecification
  from aminx.utils.autoregression import resolve_tie_groups_batch

  partial = SimpleNamespace(
    chain_index=np.zeros((1, 4), np.int32),
    residue_index=np.arange(4, dtype=np.int32)[None],
    mask=np.ones((1, 4)),
    mapping=None,
  )
  by_label = SamplingSpecification(inputs=FAB, tied_positions=[((0, 1), (0, 2))])
  with pytest.raises(TypeError, match="pdb_residue_index"):
    resolve_tie_groups_batch(by_label, partial)
  by_row = SamplingSpecification(inputs=FAB, tied_positions=[(1, 2)])
  assert _tied(resolve_tie_groups_batch(by_row, partial)) == [1, 2]


@pytest.mark.parametrize(("numbering", "resolved"), [(None, False), ("pdb_number", True)])
def test_labels_on_preprocessed_records(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
  numbering: str | None, resolved: bool,  # noqa: FBT001
) -> None:
  from aminx.host.runner import sample
  from aminx.training.dataloading import preprocess

  (tmp_path / "f.pqr").write_text(Path(FAB).read_text())
  records = tmp_path / "out.array_record"
  spec = preprocess.PreprocessingSpecification(
    input_dir=tmp_path, output_file=records, residue_numbering=numbering, num_workers=0,
  )
  real = preprocess.parse_structure

  def parse(path: Path, **kwargs: object):  # noqa: ANN202 -- force fields are not needed here
    kept = ("altloc", "residue_reading", "residue_numbering")
    return real(path, **{k: kwargs[k] for k in kept})

  reader = preprocess.ArrayRecordReader

  def records_of(path: str):  # noqa: ANN202 -- the gather step iterates a reader that cannot be
    shard = reader(path)
    return [shard.read() for _ in range(shard.num_records())]

  monkeypatch.setattr(preprocess, "parse_structure", parse)
  monkeypatch.setattr(preprocess, "ArrayRecordReader", records_of)
  preprocess.run_preprocessing_pipeline(spec)
  entry = json.loads(spec.metadata_file.read_text().splitlines()[-1])
  assert entry["positions_differ"] is (numbering is None)

  def run() -> None:
    sample(
      inputs=str(records), use_preprocessed=True, preprocessed_index_path=spec.index_file,
      split="inference", tied_positions=LABELS, num_samples=2,
    )

  # Records hold model positions under the default rule, so the run stops before reading them.
  if resolved:
    preprocess.check_labels_on_records(str(records))
  else:
    with pytest.raises(ValueError, match="model positions"):
      run()
  records.with_suffix(".jsonl").unlink()
  with pytest.raises(ValueError, match="no readable"):
    run()


@pytest.mark.parametrize("coded_first", [True, False])
def test_sample_ties_each_files_own_rows_in_a_mixed_batch(
  seen: list[list[int]], coded_first: bool,
) -> None:
  """A file with insertion codes batched with one without, in either order."""
  from aminx.host.runner import sample

  plain = str(Path(FAB).parents[1] / "1ubq.pdb")
  # 1ubq prints 1..76, so its rows are one less than the numbers.
  expected = {FAB: [60, 70], plain: [59, 69]}
  files = [FAB, plain] if coded_first else [plain, FAB]
  sample(
    inputs=files, batch_size=2, tied_positions=[((0, 60), (0, 70))], num_samples=1,
    temperature=1.0,
  )
  assert seen == [expected[f] for f in files]


@pytest.mark.parametrize("coded_first", [True, False])
def test_concatenated_inputs_keep_the_printed_numbers(
  monkeypatch: pytest.MonkeyPatch, coded_first: bool,
) -> None:
  from aminx.host import prep
  from aminx.io.residue_numbering import pdb_numbers
  from aminx.run.specs import SamplingSpecification

  monkeypatch.setattr(prep, "load_model", lambda *_a, **_k: {})
  plain = str(Path(FAB).parents[1] / "1ubq.pdb")

  def printed(inputs: list[str], **kwargs: object) -> np.ndarray:
    spec = SamplingSpecification(inputs=inputs, batch_size=len(inputs), **kwargs)
    stream, _ = prep.prep_protein_stream_and_model(spec)
    (batch,) = list(stream)
    present = np.asarray(batch.atom_mask).reshape(*np.asarray(batch.residue_index).shape, -1)
    return pdb_numbers(batch)[present.sum(-1) > 0]

  files = [FAB, plain] if coded_first else [plain, FAB]
  alone = np.concatenate([printed([f]) for f in files])
  assert np.array_equal(printed(files, pass_mode="inter"), alone)


@pytest.mark.parametrize("as_list", [False, True])
@pytest.mark.parametrize("route", ["sample", "score"])
def test_a_parsed_structure_as_input_is_refused_clearly(
  seen: list[list[int]], route: str, as_list: bool,
) -> None:
  from aminx.host.runner import sample, score
  from aminx.io.parsing import parse_structure

  protein = parse_structure(FAB)
  inputs = [protein] if as_list else protein
  with pytest.raises(TypeError, match="inputs are structure files"):
    if route == "sample":
      sample(inputs=inputs, num_samples=1)
    else:
      score(inputs=inputs, sequences_to_score=["A" * 128])
