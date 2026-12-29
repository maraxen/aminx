"""InferenceBundle padding routines.

Host-side logic to pad PyTree bundles up to fixed compile-time bucket sizes.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp

from aminx.types.bundles import InferenceBundle


def pad_bundle(bundle: InferenceBundle, target_length: int) -> InferenceBundle:
  """Pad the bundle sequence length dimension (L) up to target_length.

  This function zeroes out the padded positions and sets masks to False.
  """
  geo = bundle.geometry
  cond = bundle.conditioning
  lig = bundle.ligand

  S, L = geo.mask.shape
  if target_length <= L:
    return bundle

  pad_amt = target_length - L

  # Pad Geometry
  coords = jnp.pad(geo.coords, ((0, 0), (0, pad_amt), (0, 0), (0, 0)))
  mask = jnp.pad(geo.mask, ((0, 0), (0, pad_amt)))
  residue_index = jnp.pad(geo.residue_index, ((0, 0), (0, pad_amt)))
  chain_index = jnp.pad(geo.chain_index, ((0, 0), (0, pad_amt)))

  new_geo = eqx.tree_at(
    lambda g: (g.coords, g.mask, g.residue_index, g.chain_index),
    geo,
    (coords, mask, residue_index, chain_index),
  )

  # Pad Conditioning
  fixed_mask = jnp.pad(cond.fixed_mask, (0, pad_amt))
  fixed_tokens = jnp.pad(cond.fixed_tokens, (0, pad_amt))
  bias = jnp.pad(cond.bias, ((0, pad_amt), (0, 0)))
  # Each padded position is its own group, its own index. Id 0 would tie it to position 0's
  # group and mix its logits in. Ids must stay below target_length.
  pad_ids = jnp.arange(L, target_length, dtype=cond.tie_group_map.dtype)
  tie_group_map = jnp.concatenate(
    [cond.tie_group_map, jnp.broadcast_to(pad_ids, (*cond.tie_group_map.shape[:-1], pad_amt))],
    axis=-1,
  )
  # Preserve an identity state_position_map across the padded suffix so incremental
  # AR decoding remains eligible; pad non-identity/gapped maps with -1 (neutral gap).
  spm_dtype = cond.state_position_map.dtype
  identity_prefix = jnp.arange(L, dtype=spm_dtype)[None, :]
  is_identity_spm = jnp.all(cond.state_position_map == identity_prefix)
  identity_tail = jnp.broadcast_to(
    jnp.arange(L, target_length, dtype=spm_dtype)[None, :],
    (cond.state_position_map.shape[0], pad_amt),
  )
  identity_spm = jnp.concatenate([cond.state_position_map, identity_tail], axis=1)
  gapped_spm = jnp.pad(cond.state_position_map, ((0, 0), (0, pad_amt)), constant_values=-1)
  state_position_map = jnp.where(is_identity_spm, identity_spm, gapped_spm)
  sequence_oh = jnp.pad(cond.sequence_oh, ((0, pad_amt), (0, 0)))

  # For AR mask, pad the 2D grid
  ar_mask = jnp.pad(cond.ar_mask, ((0, 0), (0, pad_amt), (0, pad_amt)))

  new_cond = eqx.tree_at(
    lambda c: (
      c.fixed_mask,
      c.fixed_tokens,
      c.bias,
      c.tie_group_map,
      c.state_position_map,
      c.sequence_oh,
      c.ar_mask,
    ),
    cond,
    (
      fixed_mask,
      fixed_tokens,
      bias,
      tie_group_map,
      state_position_map,
      sequence_oh,
      ar_mask,
    ),
  )
  if cond.tie_weights is not None:
    new_cond = eqx.tree_at(
      lambda c: c.tie_weights,
      new_cond,
      jnp.pad(cond.tie_weights, (0, pad_amt), constant_values=1.0),
    )
  if cond.pssm_coef is not None:
    new_cond = eqx.tree_at(
      lambda c: c.pssm_coef,
      new_cond,
      jnp.pad(cond.pssm_coef, (0, pad_amt)),
    )
  if cond.pssm_bias is not None:
    new_cond = eqx.tree_at(
      lambda c: c.pssm_bias,
      new_cond,
      jnp.pad(cond.pssm_bias, ((0, pad_amt), (0, 0))),
    )
  if cond.pssm_log_odds_mask is not None:
    new_cond = eqx.tree_at(
      lambda c: c.pssm_log_odds_mask,
      new_cond,
      jnp.pad(cond.pssm_log_odds_mask, ((0, pad_amt), (0, 0))),
    )

  # Ligand is sparse/scattered or padded similarly. Ligand length is independent of protein length L.
  # It has shape (S, L_lig, A, 3) etc.
  # Usually we don't pad ligand here unless target_length is meant for ligand too.
  # Assuming ligand has its own padding upstream.

  # Wave schedule
  # Pad n_waves (dim 0) to target_length so the AR scan sees a fixed step count.
  # group_ids shape is (n_waves, max_group_size); we pad the wave axis, not the group axis.
  wave = bundle.wave
  n_waves, G = wave.group_ids.shape
  if n_waves < target_length:
    pad_wave = target_length - n_waves
    group_ids = jnp.pad(wave.group_ids, ((0, pad_wave), (0, 0)))
    group_positions = jnp.pad(wave.group_positions, ((0, pad_wave), (0, 0), (0, 0)))
    group_valid = jnp.pad(wave.group_valid, ((0, pad_wave), (0, 0)))
    position_valid = jnp.pad(wave.position_valid, ((0, pad_wave), (0, 0), (0, 0)))

    new_wave = eqx.tree_at(
      lambda w: (w.group_ids, w.group_positions, w.group_valid, w.position_valid),
      wave,
      (group_ids, group_positions, group_valid, position_valid),
    )
  else:
    new_wave = wave

  return InferenceBundle(
    geometry=new_geo,
    conditioning=new_cond,
    ligand=lig,
    wave=new_wave,
  )
