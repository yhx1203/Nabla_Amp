"""Independent observation statistics and actor-only exports for NablaPO 0.1.1.

The upstream MLP always copies the critic's normalizer into both policies.
Its independent policy EMA is restricted to encoder/decoder actors. Use that
same EMA for nabla_amp's MLP, without editing files in the installed package.
"""

import inspect
import textwrap
from contextlib import ExitStack

import nablapo
from nablapo.core import trainer


def _independent_run(files):
  # Fail on source drift instead of silently exporting a 448-D actor normalizer.
  if nablapo.__version__ != "0.1.1":
    raise RuntimeError("nabla_amp requires nablapo==0.1.1 for independent MLP normalization")
  source = textwrap.dedent(inspect.getsource(trainer.Trainer.run))
  edits = (
    ('if L.actor.input_ema > 0 and spec.family == "enc_dec":',
     'if L.actor.input_ema > 0 and spec.input_norm:'),
    ('actor = {**actor, "obs_norm": (cnorm[0], cnorm[1])}',
     'assert actor["obs_norm"][0].shape == (env.obs.hist_dim + env.obs.goal_dim,)'),
    ('actor_ema = {**actor_ema, "obs_norm": (cnorm[0], cnorm[1])}',
     'actor_ema = {**actor_ema, "obs_norm": actor["obs_norm"]}'),
    # The upstream interval must be positive and the final full save is unconditional.
    # Omit just that branch so the actor and policy_spec.json keep their normal cadence.
    ('if (it % cfg.run.full_ckpt_every == 0 and it > start_it) or last:\n'
     '            save_full(it, time.time() - t_start, env_steps)', ''),
    # The pinned trainer opens this stream without closing it on return.
    ('logf = open(out / "log.jsonl", "a")',
     'logf = files.enter_context(open(out / "log.jsonl", "a"))'),
  )
  for before, after in edits:
    if source.count(before) != 1:
      raise RuntimeError("Unsupported NablaPO trainer source. Run uv sync --locked --reinstall-package nablapo")
    source = source.replace(before, after)
  namespace = {**vars(trainer), "files": files}
  exec(compile(source, "<nabla_amp NablaPO Trainer.run>", "exec"), namespace)
  return namespace["run"]


class NablaAmpTrainer(trainer.Trainer):
  def run(self):
    actor = self.cfg.learner.actor
    if not actor.input_norm or actor.input_ema <= 0:
      raise ValueError("nabla_amp requires actor.input_norm and input_ema > 0.")
    with ExitStack() as files:
      return _independent_run(files)(self)
