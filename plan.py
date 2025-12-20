import os
import gym
import json
import hydra
import random
import torch
import pickle
import wandb
import logging
import warnings
import numpy as np
import submitit
import uuid
import time

from itertools import product
from pathlib import Path
from einops import rearrange
from omegaconf import OmegaConf, open_dict

from env.venv import SubprocVectorEnv
from custom_resolvers import replace_slash
from preprocessor import Preprocessor
from planning.evaluator import PlanEvaluator
from utils import cfg_to_dict, seed

warnings.filterwarnings("ignore")
log = logging.getLogger(__name__)

ALL_MODEL_KEYS = [
    "encoder",
    "predictor",
    "decoder",
    "proprio_encoder",
    "action_encoder",
]

# ============================================================
# Helper for launching multiple planning jobs
# ============================================================


def planning_main_in_dir(working_dir, cfg_dict):
    os.chdir(working_dir)
    return planning_main(cfg_dict=cfg_dict)


def launch_plan_jobs(
    epoch,
    cfg_dicts,
    plan_output_dir,
):
    with submitit.helpers.clean_env():
        jobs = []
        for cfg_dict in cfg_dicts:
            subdir_name = (
                f"{cfg_dict['planner']['name']}_"
                f"goal_source={cfg_dict['goal_source']}_"
                f"goal_H={cfg_dict['goal_H']}_"
                f"alpha={cfg_dict['objective']['alpha']}"
            )
            subdir_path = os.path.join(plan_output_dir, subdir_name)
            executor = submitit.AutoExecutor(
                folder=subdir_path, slurm_max_num_timeout=20
            )
            executor.update_parameters(
                **{
                    k: v
                    for k, v in cfg_dict["hydra"]["launcher"].items()
                    if k != "submitit_folder"
                }
            )
            cfg_dict["saved_folder"] = subdir_path
            cfg_dict["wandb_logging"] = False  # don't init wandb
            job = executor.submit(planning_main_in_dir, subdir_path, cfg_dict)
            jobs.append((epoch, subdir_name, job))
            print(
                f"Submitted evaluation job for checkpoint: {subdir_path}, job id: {job.job_id}"
            )
        return jobs


def build_plan_cfg_dicts(
    plan_cfg_path="",
    ckpt_base_path="",
    model_name="",
    model_epoch="final",
    planner=["gd", "cem"],
    goal_source=["dset"],
    goal_H=[1, 5, 10],
    alpha=[0, 0.1, 1],
):
    """
    Return a list of plan overrides, for model_path, add a key in the dict {"model_path": model_path}.
    """
    config_path = os.path.dirname(plan_cfg_path)
    overrides = [
        {
            "planner": p,
            "goal_source": g_source,
            "goal_H": g_H,
            "ckpt_base_path": ckpt_base_path,
            "model_name": model_name,
            "model_epoch": model_epoch,
            "objective": {"alpha": a},
        }
        for p, g_source, g_H, a in product(planner, goal_source, goal_H, alpha)
    ]
    cfg = OmegaConf.load(plan_cfg_path)
    cfg_dicts = []
    for override_args in overrides:
        planner_name = override_args["planner"]
        planner_cfg = OmegaConf.load(
            os.path.join(config_path, f"planner/{planner_name}.yaml")
        )
        cfg["planner"] = OmegaConf.merge(cfg.get("planner", {}), planner_cfg)
        override_args.pop("planner")
        cfg = OmegaConf.merge(cfg, OmegaConf.create(override_args))
        cfg_dict = OmegaConf.to_container(cfg)
        cfg_dict["planner"]["horizon"] = cfg_dict[
            "goal_H"
        ]  # assume planning horizon equals to goal horizon
        cfg_dicts.append(cfg_dict)
    return cfg_dicts


class DummyWandbRun:
    def __init__(self):
        self.mode = "disabled"

    def log(self, *args, **kwargs):
        pass

    def watch(self, *args, **kwargs):
        pass

    def config(self, *args, **kwargs):
        pass

    def finish(self):
        pass


# ============================================================
# 核心 Workspace：在这里加上 state-based data collection
# ============================================================


class PlanWorkspace:
    def __init__(
        self,
        cfg_dict: dict,
        wm: torch.nn.Module,
        dset,
        env: SubprocVectorEnv,
        env_name: str,
        frameskip: int,
        wandb_run: wandb.run,
    ):
        self.cfg_dict = cfg_dict
        self.wm = wm
        self.dset = dset
        self.env = env
        self.env_name = env_name
        self.frameskip = frameskip
        self.wandb_run = wandb_run
        self.device = next(wm.parameters()).device

        # eval seeds / counts
        self.eval_seed = [cfg_dict["seed"] * n + 1 for n in range(cfg_dict["n_evals"])]
        print("eval_seed: ", self.eval_seed)
        self.n_evals = cfg_dict["n_evals"]
        self.goal_source = cfg_dict["goal_source"]
        self.goal_H = cfg_dict["goal_H"]
        self.action_dim = self.dset.action_dim * self.frameskip
        self.debug_dset_init = cfg_dict["debug_dset_init"]

        # Objective for planner
        objective_fn = hydra.utils.call(cfg_dict["objective"])

        # Preprocessor for WM / planner
        self.data_preprocessor = Preprocessor(
            action_mean=self.dset.action_mean,
            action_std=self.dset.action_std,
            state_mean=self.dset.state_mean,
            state_std=self.dset.state_std,
            proprio_mean=self.dset.proprio_mean,
            proprio_std=self.dset.proprio_std,
            transform=self.dset.transform,
        )

        # 构造起点-终点（obs_0, obs_g, state_0, state_g）
        if self.cfg_dict["goal_source"] == "file":
            self.prepare_targets_from_file(cfg_dict["goal_file_path"])
        else:
            self.prepare_targets()

        # Evaluator：rollout actions in env to compute success + get full trajectories
        self.evaluator = PlanEvaluator(
            obs_0=self.obs_0,
            obs_g=self.obs_g,
            state_0=self.state_0,
            state_g=self.state_g,
            env=self.env,
            wm=self.wm,
            frameskip=self.frameskip,
            seed=self.eval_seed,
            preprocessor=self.data_preprocessor,
            n_plot_samples=self.cfg_dict["n_plot_samples"],
        )

        if self.wandb_run is None or isinstance(
            self.wandb_run, wandb.sdk.lib.disabled.RunDisabled
        ):
            self.wandb_run = DummyWandbRun()

        self.log_filename = "logs.json"

        # Planner
        self.planner = hydra.utils.instantiate(
            self.cfg_dict["planner"],
            wm=self.wm,
            env=self.env,  # only for mpc
            action_dim=self.action_dim,
            objective_fn=objective_fn,
            preprocessor=self.data_preprocessor,
            evaluator=self.evaluator,
            wandb_run=self.wandb_run,
            log_filename=self.log_filename,
        )

        # optional: assume planning horizon equals to goal horizon
        from planning.mpc import MPCPlanner

        if isinstance(self.planner, MPCPlanner):
            self.planner.sub_planner.horizon = cfg_dict["goal_H"]
            self.planner.n_taken_actions = cfg_dict["goal_H"]
        else:
            self.planner.horizon = cfg_dict["goal_H"]

        # dump plan targets (multi-use)
        self.dump_targets()

        # ======== State-based Distillation: Data Collection ========
        self.collect_data = self.cfg_dict.get("data_collection", {}).get(
            "enabled", False
        )
        self.collected_buffer = []

        if self.collect_data:
            self.save_dir = Path(self.cfg_dict["data_collection"]["save_dir"])
            self.save_dir.mkdir(parents=True, exist_ok=True)

            # meta for DP
            self.raw_action_dim = self.cfg_dict.get("data_collection", {}).get(
                "action_dim", 2
            )
            self.frameskip_val = self.cfg_dict.get("data_collection", {}).get(
                "frameskip", self.frameskip
            )
            self.success_threshold = self.cfg_dict.get(
                "data_collection", {}
            ).get("success_threshold", 0.95)
            self.buffer_flush_size = self.cfg_dict.get(
                "data_collection", {}
            ).get("flush_every", 100)

            print(
                f"[Data Collection] Enabled. Saving state-based data to {self.save_dir}.\n"
                f"  - action_dim={self.raw_action_dim}, frameskip={self.frameskip_val}"
            )

    # ============================================================
    # 构造起点 / 终点 / ground-truth actions
    # ============================================================

    def prepare_targets(self):
        states = []
        actions = []
        observations = []

        if self.goal_source == "random_state":
            # 用 dset 更新 env config
            observations, states, actions, env_info = self.sample_traj_segment_from_dset(
                traj_len=2
            )
            self.env.update_env(env_info)

            # env 中随机采样起点-终点 state
            rand_init_state, rand_goal_state = self.env.sample_random_init_goal_states(
                self.eval_seed
            )
            if self.env_name == "deformable_env":
                rand_init_state = np.array([x[0] for x in states])

            obs_0, state_0 = self.env.prepare(self.eval_seed, rand_init_state)
            obs_g, state_g = self.env.prepare(self.eval_seed, rand_goal_state)

            # 加一维 t 方便后续
            for k in obs_0.keys():
                obs_0[k] = np.expand_dims(obs_0[k], axis=1)
                obs_g[k] = np.expand_dims(obs_g[k], axis=1)

            self.obs_0 = obs_0
            self.obs_g = obs_g
            self.state_0 = rand_init_state  # (B, d_state)
            self.state_g = rand_goal_state
            self.gt_actions = None
        else:
            # 用 dset 构造固定的 short-horizon 起点 / goal
            traj_len = self.frameskip * self.goal_H + 1
            observations, states, actions, env_info = self.sample_traj_segment_from_dset(
                traj_len=traj_len
            )
            self.env.update_env(env_info)

            # init_state: 从 trajectories 的 offset 处取第一帧
            init_state = [x[0] for x in states]
            init_state = np.array(init_state)  # (B, d_state)

            # actions: (B, traj_len-1, action_dim) normalized in WM-space
            actions = torch.stack(actions)  # (B, traj_len-1, action_dim)
            if self.goal_source == "random_action":
                actions = torch.randn_like(actions)

            # wm_actions: shape (B, goal_H, frameskip * action_dim)
            wm_actions = rearrange(
                actions, "b (t f) d -> b t (f d)", f=self.frameskip
            )

            # 用 Preprocessor 反归一化成 env-level actions
            exec_actions = self.data_preprocessor.denormalize_actions(actions)

            # 在 env 中 roll 这条 action 序列，得到 obs 和 state 的 “ground truth”
            rollout_obses, rollout_states = self.env.rollout(
                self.eval_seed, init_state, exec_actions.numpy()
            )

            # obs_0 / obs_g: 只存起点 / 终点 obs（方便 evaluator / 可视化）
            self.obs_0 = {
                key: np.expand_dims(arr[:, 0], axis=1)
                for key, arr in rollout_obses.items()
            }
            self.obs_g = {
                key: np.expand_dims(arr[:, -1], axis=1)
                for key, arr in rollout_obses.items()
            }

            # 起点 / 终点 state
            self.state_0 = init_state  # (B, d_state)
            self.state_g = rollout_states[:, -1]  # (B, d_state)

            # ground-truth actions in WM-space（给 debug_dset_init 用）
            self.gt_actions = wm_actions

    def sample_traj_segment_from_dset(self, traj_len):
        states = []
        actions = []
        observations = []
        env_info = []

        # Check if any trajectory is long enough
        valid_traj = [
            self.dset[i][0]["visual"].shape[0]
            for i in range(len(self.dset))
            if self.dset[i][0]["visual"].shape[0] >= traj_len
        ]
        if len(valid_traj) == 0:
            raise ValueError("No trajectory in the dataset is long enough.")

        # sample init_states from dset
        for _ in range(self.n_evals):
            max_offset = -1
            while max_offset < 0:  # filter out traj that are not long enough
                traj_id = random.randint(0, len(self.dset) - 1)
                obs, act, state, e_info = self.dset[traj_id]
                max_offset = obs["visual"].shape[0] - traj_len
            state = state.numpy()
            offset = random.randint(0, max_offset)
            obs_seg = {
                key: arr[offset : offset + traj_len]
                for key, arr in obs.items()
            }
            state_seg = state[offset : offset + traj_len]
            act_seg = act[offset : offset + self.frameskip * self.goal_H]

            actions.append(act_seg)
            states.append(state_seg)
            observations.append(obs_seg)
            env_info.append(e_info)
        return observations, states, actions, env_info

    def prepare_targets_from_file(self, file_path):
        with open(file_path, "rb") as f:
            data = pickle.load(f)
        self.obs_0 = data["obs_0"]
        self.obs_g = data["obs_g"]
        self.state_0 = data["state_0"]
        self.state_g = data["state_g"]
        self.gt_actions = data["gt_actions"]
        self.goal_H = data["goal_H"]

    def dump_targets(self):
        with open("plan_targets.pkl", "wb") as f:
            pickle.dump(
                {
                    "obs_0": self.obs_0,
                    "obs_g": self.obs_g,
                    "state_0": self.state_0,
                    "state_g": self.state_g,
                    "gt_actions": self.gt_actions,
                    "goal_H": self.goal_H,
                },
                f,
            )
        file_path = os.path.abspath("plan_targets.pkl")
        print(f"Dumped plan targets to {file_path}")

    # ============================================================
    # State-based Distillation: 保存完整 (state, action) 轨迹
    # ============================================================

    def save_successful_trajectories(self, successes, actions, e_states):
        """
        保存短程成功规划产生的完整轨迹：
          - state:  (T+1, state_dim)   来自 env.rollout 的 e_states
          - action: (T,   action_dim)  env-level 去归一化动作
          - frameskip: 元信息
        """
        if not self.collect_data:
            return

        threshold = self.success_threshold

        # planner 返回的 actions: shape (B, goal_H, frameskip * action_dim) or (B, goal_H, action_dim)
        actions_tensor = actions.detach().cpu()  # WM-space, normalized

        # 展开 frameskip 维： (B, goal_H, F*D) -> (B, goal_H*F, D)
        expected_flat_dim = self.raw_action_dim * self.frameskip_val
        if actions_tensor.shape[-1] == expected_flat_dim:
            actions_tensor = rearrange(
                actions_tensor,
                "b t (f d) -> b (t f) d",
                f=self.frameskip_val,
                d=self.raw_action_dim,
            )
        # 此时 actions_tensor: (B, T_total, D) in WM-space (normalized)

        # 反归一化到 env-level actions
        exec_actions = self.data_preprocessor.denormalize_actions(actions_tensor)
        exec_actions_np = exec_actions.numpy().astype(np.float32)

        success_count = 0
        for i in range(self.n_evals):
            if successes[i] >= threshold:
                # e_states[i]: (T_total+1, state_dim)
                state_traj = e_states[i].astype(np.float32)
                action_traj = exec_actions_np[i]  # (T_total, action_dim)

                data_sample = {
                    "state": state_traj,
                    "action": action_traj,
                    "frameskip": self.frameskip_val,
                }
                self.collected_buffer.append(data_sample)
                success_count += 1

        print(
            f"[Data Collection] Collected {success_count}/{self.n_evals} successful trajectories."
        )

        # flush to disk if buffer large enough
        if len(self.collected_buffer) >= self.buffer_flush_size:
            unique_id = uuid.uuid4().hex[:8]
            filename = f"state_teacher_batch_{time.time()}_{unique_id}.pkl"
            save_path = self.save_dir / filename
            with open(save_path, "wb") as f:
                pickle.dump(self.collected_buffer, f)
            print(
                f"[Data Collection] Saved {len(self.collected_buffer)} samples to {save_path}"
            )
            self.collected_buffer = []

    # ============================================================
    # 执行 planning + optional state-based data collection
    # ============================================================

    def perform_planning(self):
        if self.debug_dset_init:
            actions_init = self.gt_actions
        else:
            actions_init = None

        print(f"[Planner] Starting planning for {self.n_evals} instances...")
        actions, action_len = self.planner.plan(
            obs_0=self.obs_0,
            obs_g=self.obs_g,
            actions=actions_init,
        )

        # 在 env 里执行一次，评估 success，并拿到完整 e_states
        logs, successes, e_obses, e_states = self.evaluator.eval_actions(
            actions.detach(), action_len, save_video=False, filename="output_final"
        )

        # 保存 state-based 蒸馏数据
        if self.collect_data:
            self.save_successful_trajectories(successes, actions, e_states)

        logs = {f"final_eval/{k}": v for k, v in logs.items()}
        if self.wandb_run:
            self.wandb_run.log(logs)
        logs_entry = {
            key: (
                value.item()
                if isinstance(value, (np.float32, np.int32, np.int64))
                else value
            )
            for key, value in logs.items()
        }
        with open(self.log_filename, "a") as file:
            file.write(json.dumps(logs_entry) + "\n")
        return logs


# ============================================================
# Model loading & hydra main
# ============================================================


def load_ckpt(snapshot_path, device):
    with snapshot_path.open("rb") as f:
        payload = torch.load(f, map_location=device)
    loaded_keys = []
    result = {}
    for k, v in payload.items():
        if k in ALL_MODEL_KEYS:
            loaded_keys.append(k)
            result[k] = v.to(device)
    result["epoch"] = payload["epoch"]
    return result


def load_model(model_ckpt, train_cfg, num_action_repeat, device):
    result = {}
    if model_ckpt.exists():
        result = load_ckpt(model_ckpt, device)
        print(f"Resuming from epoch {result['epoch']}: {model_ckpt}")

    if "encoder" not in result:
        result["encoder"] = hydra.utils.instantiate(
            train_cfg.encoder,
        )
    if "predictor" not in result:
        raise ValueError("Predictor not found in model checkpoint")

    if train_cfg.has_decoder and "decoder" not in result:
        base_path = os.path.dirname(os.path.abspath(__file__))
        if train_cfg.env.decoder_path is not None:
            decoder_path = os.path.join(base_path, train_cfg.env.decoder_path)
            ckpt = torch.load(decoder_path)
            if isinstance(ckpt, dict):
                result["decoder"] = ckpt["decoder"]
            else:
                result["decoder"] = torch.load(decoder_path)
        else:
            raise ValueError(
                "Decoder path not found in model checkpoint "
                "and is not provided in config"
            )
    elif not train_cfg.has_decoder:
        result["decoder"] = None
    # 对我们来说 decoder 不重要，直接置 None
    result["decoder"] = None

    model = hydra.utils.instantiate(
        train_cfg.model,
        encoder=result["encoder"],
        proprio_encoder=result["proprio_encoder"],
        action_encoder=result["action_encoder"],
        predictor=result["predictor"],
        decoder=result["decoder"],
        proprio_dim=train_cfg.proprio_emb_dim,
        action_dim=train_cfg.action_emb_dim,
        concat_dim=train_cfg.concat_dim,
        num_action_repeat=num_action_repeat,
        num_proprio_repeat=train_cfg.num_proprio_repeat,
    )
    model.to(device)
    return model


def planning_main(cfg_dict):
    output_dir = cfg_dict["saved_folder"]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if cfg_dict["wandb_logging"]:
        wandb_run = wandb.init(
            project=f"plan_{cfg_dict['planner']['name']}", config=cfg_dict
        )
        wandb.run.name = "{}".format(output_dir.split("plan_outputs/")[-1])
    else:
        wandb_run = None

    ckpt_base_path = cfg_dict["ckpt_base_path"]
    model_path = f"{ckpt_base_path}/outputs/{cfg_dict['model_name']}/"
    with open(os.path.join(model_path, "hydra.yaml"), "r") as f:
        model_cfg = OmegaConf.load(f)

    seed(cfg_dict["seed"])
    _, dset = hydra.utils.call(
        model_cfg.env.dataset,
        num_hist=model_cfg.num_hist,
        num_pred=model_cfg.num_pred,
        frameskip=model_cfg.frameskip,
    )
    dset = dset["valid"]

    num_action_repeat = model_cfg.num_action_repeat
    model_ckpt = (
        Path(model_path) / "checkpoints" / f"model_{cfg_dict['model_epoch']}.pth"
    )
    model = load_model(model_ckpt, model_cfg, num_action_repeat, device=device)

    # use dummy vector env for wall and deformable envs
    if model_cfg.env.name == "wall" or model_cfg.env.name == "deformable_env":
        from env.serial_vector_env import SerialVectorEnv

        env = SerialVectorEnv(
            [
                gym.make(model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs)
                for _ in range(cfg_dict["n_evals"])
            ]
        )
    else:
        env = SubprocVectorEnv(
            [
                lambda: gym.make(
                    model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs
                )
                for _ in range(cfg_dict["n_evals"])
            ]
        )

    plan_workspace = PlanWorkspace(
        cfg_dict=cfg_dict,
        wm=model,
        dset=dset,
        env=env,
        env_name=model_cfg.env.name,
        frameskip=model_cfg.frameskip,
        wandb_run=wandb_run,
    )

    logs = plan_workspace.perform_planning()
    return logs


@hydra.main(config_path="conf", config_name="plan")
def main(cfg: OmegaConf):
    with open_dict(cfg):
        cfg["saved_folder"] = os.getcwd()
        log.info(f"Planning result saved dir: {cfg['saved_folder']}")
    cfg_dict = cfg_to_dict(cfg)
    cfg_dict["wandb_logging"] = True
    planning_main(cfg_dict)


if __name__ == "__main__":
    main()
