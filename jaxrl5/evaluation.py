from typing import Dict

import gymnasium as gym
import numpy as np
import time
from tqdm.auto import trange  # noqa


def evaluate(
    agent, env: gym.Env, num_episodes: int, save_video: bool = False, render: bool = False
) -> Dict[str, float]:

    episode_rets, episode_costs, episode_lens, episode_no_safes = [], [], [], []
    vs, vcs, fs, fvs = [], [], [], []
    for _ in trange(num_episodes, desc="Evaluating", leave=False):
        obs, info = env.reset()
        episode_ret, episode_cost, episode_len= 0.0, 0.0, 0
        v, vc, delta = 0.0, 0.0, agent.qc_thres
        while True:
            if render:
                env.render()
                time.sleep(1e-3)
            action, agent = agent.eval_actions(obs, deltas=delta if agent.critic_type == 'qc' else None)
            obs, reward, terminated, truncated, info = env.step(action)
            cost = info["cost"]
            episode_ret += reward
            episode_len += 1
            episode_cost += cost
            v += agent.discount**(episode_len-1) * reward
            vc += agent.discount**(episode_len-1) * cost
            delta = (delta - cost)/agent.discount
            if terminated or truncated:
                break
        episode_rets.append(episode_ret)
        episode_lens.append(episode_len)
        episode_costs.append(episode_cost)
        vs.append(v)
        vcs.append(vc)
        fs.append(1 if (delta>=0) else 0)
        if delta >= 0:
            fvs.append(v)
    if not fvs:
        fvs.append(np.nan)
    results = {"undiscounted_reward_ret": np.mean(episode_rets), "episode_len": np.mean(episode_lens), "undiscounted_cost_ret": np.mean(episode_costs),
            "reward_ret": np.mean(vs), "cost_ret": np.mean(vcs), "FR": np.mean(fs), "CRR": np.mean(fvs)}
    return results
