"""ORION detailed evaluator.

Same loop as Habitat's HabitatEvaluator (single-agent PointNav), plus:
  * per-step logging to a CSV file: action, distance to goal, the ORION
    success head's P(success), the critic value, and episode outcome;
  * an optional confidence-gated STOP (off unless ORION_GATE_THRESHOLD is set).

Environment variables:
  ORION_EPISODE_LOG     path of the CSV file to write (default: orion_steps.csv)
  ORION_RUN             run name stored in each row (default: run)
  ORION_GATE_THRESHOLD  if set, block STOP when the gate signal is below it
  ORION_GATE_SIGNAL     "head" (ORION success head, default) or "value" (critic)

Use with:
  habitat_baselines.evaluator._target_=habitat_baselines.rl.ppo.orion_detailed_evaluator.DetailedEvaluator
"""

import csv
import os
from collections import defaultdict
from typing import Any, Dict

import numpy as np
import torch
import tqdm

from habitat import logger
from habitat_baselines.common.obs_transformers import (
    apply_obs_transforms_batch,
)
from habitat_baselines.rl.ppo.evaluator import pause_envs
from habitat_baselines.rl.ppo.habitat_evaluator import HabitatEvaluator
from habitat_baselines.utils.common import (
    batch_obs,
    get_action_space_info,
    inference_mode,
)
from habitat_baselines.utils.info_dict import extract_scalars_from_info

STOP_ACTION = (
    0  # PointNav action order: stop, move_forward, turn_left, turn_right
)

COLUMNS = [
    "run",
    "scene",
    "episode",
    "step",
    "action",
    "gated",
    "p_success",
    "value",
    "dist_after",
    "done",
    "success",
    "spl",
]


class DetailedEvaluator(HabitatEvaluator):
    def evaluate_agent(
        self,
        agent,
        envs,
        config,
        checkpoint_index,
        step_id,
        writer,
        device,
        obs_transforms,
        env_spec,
        rank0_keys,
    ):
        log_path = os.environ.get("ORION_EPISODE_LOG", "orion_steps.csv")
        run_name = os.environ.get("ORION_RUN", "run")
        gate_raw = os.environ.get("ORION_GATE_THRESHOLD", "").strip()
        gate = float(gate_raw) if gate_raw else None
        gate_signal = os.environ.get("ORION_GATE_SIGNAL", "head").strip()

        policy = agent.actor_critic
        head = None
        aux = getattr(policy, "aux_loss_modules", None)
        if aux is not None and "orion" in aux:
            head = aux["orion"]
        if gate is not None and gate_signal == "head" and head is None:
            raise ValueError(
                "ORION_GATE_SIGNAL=head needs a checkpoint with the ORION head"
            )
        logger.info(
            f"DetailedEvaluator: log={log_path} run={run_name} gate={gate} "
            f"signal={gate_signal} head={'yes' if head is not None else 'no'}"
        )

        captured: Dict[str, torch.Tensor] = {}

        def _hook(module, inputs, output):
            captured["features"] = output[0]

        hook_handle = policy.net.register_forward_hook(_hook)

        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        log_file = open(log_path, "w", newline="")  # noqa: SIM115
        log = csv.writer(log_file)
        log.writerow(COLUMNS)

        observations = envs.reset()
        observations = envs.post_step(observations)
        batch = batch_obs(observations, device=device)
        batch = apply_obs_transforms_batch(batch, obs_transforms)  # type: ignore

        action_shape, discrete_actions = get_action_space_info(
            policy.policy_action_space
        )
        n_envs_cfg = config.habitat_baselines.num_environments
        current_episode_reward = torch.zeros(envs.num_envs, 1, device="cpu")
        hidden = torch.zeros(
            (n_envs_cfg, *policy.hidden_state_shape), device=device
        )
        prev_actions = torch.zeros(
            n_envs_cfg,
            *action_shape,
            device=device,
            dtype=torch.long if discrete_actions else torch.float,
        )
        not_done_masks = torch.zeros(
            n_envs_cfg, *agent.masks_shape, device=device, dtype=torch.bool
        )
        stats_episodes: Dict[Any, Any] = {}
        ep_eval_count: Dict[Any, int] = defaultdict(lambda: 0)
        step_in_ep = [0] * envs.num_envs

        n_eval = config.habitat_baselines.test_episode_count
        evals_per_ep = config.habitat_baselines.eval.evals_per_ep
        if n_eval == -1:
            n_eval = sum(envs.number_of_episodes)
        total_eps = sum(envs.number_of_episodes)
        if 1 < total_eps < n_eval:
            n_eval = total_eps

        pbar = tqdm.tqdm(total=n_eval * evals_per_ep)
        agent.eval()
        n_gated = 0
        while (
            len(stats_episodes) < n_eval * evals_per_ep and envs.num_envs > 0
        ):
            current_episodes_info = envs.current_episodes()

            with inference_mode():
                action_data = policy.act(
                    batch,
                    hidden,
                    prev_actions,
                    not_done_masks,
                    deterministic=False,
                )
                features = captured["features"]
                values = action_data.values.view(-1).float().cpu()
                if head is not None:
                    p_succ = (
                        torch.sigmoid(head.predict_logits(features))
                        .view(-1)
                        .cpu()
                    )
                else:
                    p_succ = torch.full_like(values, float("nan"))

                gated_flags = [0] * envs.num_envs
                if gate is not None:
                    signal = p_succ if gate_signal == "head" else values
                    for i in range(envs.num_envs):
                        a = int(action_data.actions[i].item())
                        if a == STOP_ACTION and float(signal[i]) < gate:
                            probs = (
                                policy.action_distribution(features)
                                .probs[i]
                                .clone()
                            )
                            probs[STOP_ACTION] = 0.0
                            if float(probs.sum()) <= 0:
                                continue
                            new_a = torch.multinomial(probs / probs.sum(), 1)
                            action_data.actions[i] = new_a.to(
                                action_data.actions.dtype
                            )
                            gated_flags[i] = 1
                            n_gated += 1

                hidden = action_data.rnn_hidden_states
                prev_actions.copy_(action_data.actions)  # type: ignore

            step_data = [int(a.item()) for a in action_data.env_actions.cpu()]
            outputs = envs.step(step_data)
            observations, rewards_l, dones, infos = [
                list(x) for x in zip(*outputs)
            ]
            policy_infos = policy.get_extra(action_data, infos, dones)
            for i in range(len(policy_infos)):
                infos[i].update(policy_infos[i])

            observations = envs.post_step(observations)
            batch = batch_obs(observations, device=device)  # type: ignore
            batch = apply_obs_transforms_batch(batch, obs_transforms)  # type: ignore

            not_done_masks = torch.tensor(
                [[not d] for d in dones], dtype=torch.bool, device="cpu"
            ).repeat(1, *agent.masks_shape)
            rewards = torch.tensor(
                rewards_l, dtype=torch.float, device="cpu"
            ).unsqueeze(1)
            current_episode_reward += rewards
            next_episodes_info = envs.current_episodes()

            envs_to_pause = []
            for i in range(envs.num_envs):
                ep = current_episodes_info[i]
                done = not not_done_masks[i].any().item()
                info = infos[i]
                log.writerow(
                    [
                        run_name,
                        os.path.basename(str(ep.scene_id)),
                        ep.episode_id,
                        step_in_ep[i],
                        step_data[i],
                        gated_flags[i],
                        "%.5f" % float(p_succ[i]),
                        "%.5f" % float(values[i]),
                        "%.4f"
                        % float(info.get("distance_to_goal", float("nan"))),
                        int(done),
                        "%.0f" % float(info.get("success", 0.0))
                        if done
                        else "",
                        "%.4f" % float(info.get("spl", 0.0)) if done else "",
                    ]
                )
                step_in_ep[i] += 1

                if (
                    ep_eval_count[
                        (
                            next_episodes_info[i].scene_id,
                            next_episodes_info[i].episode_id,
                        )
                    ]
                    == evals_per_ep
                ):
                    envs_to_pause.append(i)

                if done:
                    pbar.update()
                    episode_stats = {
                        "reward": current_episode_reward[i].item()
                    }
                    episode_stats.update(extract_scalars_from_info(info))
                    current_episode_reward[i] = 0
                    k = (ep.scene_id, ep.episode_id)
                    ep_eval_count[k] += 1
                    stats_episodes[(k, ep_eval_count[k])] = episode_stats
                    step_in_ep[i] = 0

            not_done_masks = not_done_masks.to(device=device)
            (
                envs,
                hidden,
                not_done_masks,
                current_episode_reward,
                prev_actions,
                batch,
                _,
            ) = pause_envs(
                envs_to_pause,
                envs,
                hidden,
                not_done_masks,
                current_episode_reward,
                prev_actions,
                batch,
                None,
            )
            if envs_to_pause:
                step_in_ep = [
                    s
                    for j, s in enumerate(step_in_ep)
                    if j not in envs_to_pause
                ]
            if any(envs_to_pause):
                policy.on_envs_pause(envs_to_pause)

        pbar.close()
        hook_handle.remove()
        log_file.close()

        all_ks = set()
        for ep_stats in stats_episodes.values():
            all_ks.update(ep_stats.keys())
        aggregated = {
            k: np.mean([v[k] for v in stats_episodes.values() if k in v])
            for k in all_ks
        }
        for k, v in aggregated.items():
            logger.info(f"Average episode {k}: {v:.4f}")
        logger.info(
            f"DetailedEvaluator: STOP actions blocked by gate = {n_gated}"
        )

        writer.add_scalar(
            "eval_reward/average_reward", aggregated["reward"], step_id
        )
        for k, v in aggregated.items():
            if k != "reward":
                writer.add_scalar(f"eval_metrics/{k}", v, step_id)
