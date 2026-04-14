#!/usr/bin/env python3
"""
ppo_trainer.py  —  External PPO Training Script

This script runs OUTSIDE the ROS node but communicates with rl_env_node.py
via ROS2 topics. It acts as the "brain" that collects experience from the
sim and updates the ActorCritic network using PPO.

Communication:
  Subscribes:
    /rl/observation   Float32MultiArray  – lidar(1080) + speed(1)
    /rl/reward        Float32            – per-step reward
    /rl/done          Bool               – episode terminal flag
    /rl/episode_info  String             – JSON episode summary

  Publishes:
    /rl/action        Float32MultiArray  – [steering, speed]
    /rl/reset         Empty              – triggers episode reset

Usage:
    # Terminal 1: launch simulator
    ros2 launch f1tenth_gym_ros gym_bridge_launch.py

    # Terminal 2: launch environment node
    ros2 run <your_pkg> rl_env_node.py

    # Terminal 3: run this trainer
    python3 ppo_trainer.py

    # Optional: monitor training
    tensorboard --logdir runs/
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Bool, String, Empty
from std_msgs.msg import Float32MultiArray

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import time
import json
import os
import threading
from collections import deque
from torch.utils.tensorboard import SummaryWriter

from ppo_model import ActorCritic, STEERING_MAX, SPEED_MIN, SPEED_MAX

# ── PPO Hyperparameters ───────────────────────────────────────────────────────

LIDAR_DIM       = 1080
OBS_DIM         = LIDAR_DIM + 1   # lidar + speed

ROLLOUT_STEPS   = 2048    # steps to collect before each update
EPOCHS          = 10      # PPO update epochs per rollout
MINIBATCH_SIZE  = 256
GAMMA           = 0.99    # discount factor
GAE_LAMBDA      = 0.95    # GAE smoothing
CLIP_EPS        = 0.2     # PPO clipping epsilon
VF_COEFF        = 0.5     # value loss coefficient
ENT_COEFF       = 0.01    # entropy bonus coefficient
MAX_GRAD_NORM   = 0.5     # gradient clipping
LR              = 3e-4    # Adam learning rate

TOTAL_TIMESTEPS = 2_000_000   # total env steps to train for
SAVE_INTERVAL   = 50_000      # save model every N steps
EVAL_DETERMINISTIC = False    # use stochastic policy during training

MODEL_SAVE_PATH = "ppo_f1tenth_straightness_reward.pth"
LOG_DIR         = "runs/ppo_f1tenth"
DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"

# ── ROS Trainer Node ──────────────────────────────────────────────────────────

class PPOTrainerNode(Node):
    """
    Thin ROS2 node that sends actions and collects (obs, reward, done).
    The heavy PPO logic lives in PPOTrainer below.
    """

    def __init__(self):
        super().__init__('ppo_trainer_node')

        # Latest values from env
        self.latest_obs    : np.ndarray = np.zeros(OBS_DIM, dtype=np.float32)
        self.latest_reward : float      = 0.0
        self.latest_done   : bool       = False
        self.new_reward    : bool       = False
        self.obs_lock = threading.Lock()

        self.action_pub = self.create_publisher(
            Float32MultiArray, '/rl/action', 10)

        self.reset_pub = self.create_publisher(
            Empty, '/rl/reset', 10)

        self.create_subscription(
            Float32MultiArray, '/rl/observation', self._obs_cb, 10)

        self.create_subscription(
            Float32, '/rl/reward', self._reward_cb, 10)

        self.create_subscription(
            Bool, '/rl/done', self._done_cb, 10)

        self.create_subscription(
            String, '/rl/episode_info', self._info_cb, 10)

        self.get_logger().info(
            f"PPO Trainer ready | device={DEVICE} | "
            f"rollout_steps={ROLLOUT_STEPS} | lr={LR}"
        )

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _obs_cb(self, msg: Float32MultiArray):
        with self.obs_lock:
            self.latest_obs = np.array(msg.data, dtype=np.float32)

    def _reward_cb(self, msg: Float32):
        self.latest_reward = msg.data
        self.new_reward    = True

    def _done_cb(self, msg: Bool):
        self.latest_done = msg.data

    def _info_cb(self, msg: String):
        try:
            info = json.loads(msg.data)
            self.get_logger().info(f"Episode info: {info}")
        except Exception:
            pass

    # ── Action publisher ──────────────────────────────────────────────────────

    def send_action(self, steering: float, speed: float):
        msg      = Float32MultiArray()
        msg.data = [steering, speed]
        self.action_pub.publish(msg)

    def send_reset(self):
        self.reset_pub.publish(Empty())
        time.sleep(0.5)   # give sim time to teleport before next step
        self.latest_done   = False
        self.latest_reward = 0.0
        self.new_reward    = False

    # ── Blocking step helper ──────────────────────────────────────────────────

    def get_obs(self) -> np.ndarray:
        """Return latest observation (thread-safe copy)."""
        with self.obs_lock:
            return self.latest_obs.copy()


# ── PPO Rollout Buffer ────────────────────────────────────────────────────────

class RolloutBuffer:
    def __init__(self, size: int, obs_dim: int, device: str):
        self.size   = size
        self.device = device
        self.ptr    = 0
        self.full   = False

        self.obs        = np.zeros((size, obs_dim),  dtype=np.float32)
        self.actions    = np.zeros((size, 2),        dtype=np.float32)  # raw pre-squash
        self.raw_actions= np.zeros((size, 2),        dtype=np.float32)
        self.rewards    = np.zeros(size,              dtype=np.float32)
        self.dones      = np.zeros(size,              dtype=np.float32)
        self.values     = np.zeros(size,              dtype=np.float32)
        self.log_probs  = np.zeros(size,              dtype=np.float32)
        self.advantages = np.zeros(size,              dtype=np.float32)
        self.returns    = np.zeros(size,              dtype=np.float32)

    def add(self, obs, action, raw_action, reward, done, value, log_prob):
        i = self.ptr
        self.obs[i]         = obs
        self.actions[i]     = action
        self.raw_actions[i] = raw_action
        self.rewards[i]     = reward
        self.dones[i]       = done
        self.values[i]      = value
        self.log_probs[i]   = log_prob
        self.ptr            = (i + 1) % self.size
        if self.ptr == 0:
            self.full = True

    def compute_gae(self, last_value: float, gamma: float, lam: float):
        """Generalised Advantage Estimation."""
        last_adv = 0.0
        size     = self.size

        for t in reversed(range(size)):
            next_val  = last_value if t == size - 1 else self.values[t + 1]
            next_done = self.dones[t]
            delta     = self.rewards[t] + gamma * next_val * (1.0 - next_done) - self.values[t]
            last_adv  = delta + gamma * lam * (1.0 - next_done) * last_adv
            self.advantages[t] = last_adv

        self.returns = self.advantages + self.values

    def get_tensors(self, device: str):
        """Return all buffer contents as tensors."""
        to_t = lambda x: torch.FloatTensor(x).to(device)
        return (
            to_t(self.obs),
            to_t(self.raw_actions),
            to_t(self.log_probs),
            to_t(self.advantages),
            to_t(self.returns),
            to_t(self.values),
        )


# ── Main PPO Trainer ──────────────────────────────────────────────────────────

class PPOTrainer:

    def __init__(self, ros_node: PPOTrainerNode):
        self.node   = ros_node
        self.device = DEVICE

        # Network
        self.model  = ActorCritic(lidar_dim=LIDAR_DIM).to(self.device)
        self.optim  = optim.Adam(self.model.parameters(), lr=LR, eps=1e-5)
        self.buffer = RolloutBuffer(ROLLOUT_STEPS, OBS_DIM, self.device)

        # Load checkpoint if exists
        if os.path.exists(MODEL_SAVE_PATH):
            self.model.load(MODEL_SAVE_PATH, self.device)
            print(f"[PPOTrainer] Resumed from checkpoint: {MODEL_SAVE_PATH}")

        # Logging
        self.writer        = SummaryWriter(LOG_DIR)
        self.total_steps   = 0
        self.episode_count = 0
        self.ep_rewards    = deque(maxlen=20)   # rolling mean

        print(f"[PPOTrainer] Initialised on {self.device}")
        print(f"  Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

    # ── Collect rollout ───────────────────────────────────────────────────────

    def collect_rollout(self):
        """
        Collect ROLLOUT_STEPS of experience from the simulator.
        Blocks while waiting for observations from the env node.
        """
        self.model.eval()
        self.buffer.ptr  = 0
        self.buffer.full = False

        obs = self.node.get_obs()

        for step in range(ROLLOUT_STEPS):
            # Spin ROS until we have a fresh observation
            rclpy.spin_once(self.node, timeout_sec=0.1)

            lidar_t = torch.FloatTensor(obs[:LIDAR_DIM]).unsqueeze(0).to(self.device)

            with torch.no_grad():
                action, log_prob, _, value, raw_action = \
                    self.model.get_action_and_value(lidar_t)

            action_np     = action.squeeze(0).cpu().numpy()
            raw_action_np = raw_action.squeeze(0).cpu().numpy()
            value_f       = value.item()
            log_prob_f    = log_prob.item()

            # Send action
            self.node.send_action(float(action_np[0]), float(action_np[1]))

            # Wait a short time for the sim to process and reward to arrive
            deadline = time.time() + 0.15
            while not self.node.new_reward and time.time() < deadline:
                rclpy.spin_once(self.node, timeout_sec=0.02)
            self.node.new_reward = False

            reward = self.node.latest_reward
            done   = self.node.latest_done
            next_obs = self.node.get_obs()

            self.buffer.add(
                obs, action_np, raw_action_np,
                reward, float(done), value_f, log_prob_f
            )

            self.total_steps += 1
            obs = next_obs

            if done:
                self.episode_count += 1
                self.ep_rewards.append(reward)    # last reward; episode summary logged separately
                self.node.send_reset()
                rclpy.spin_once(self.node, timeout_sec=0.6)
                obs = self.node.get_obs()

        # Bootstrap last value for GAE
        lidar_t = torch.FloatTensor(obs[:LIDAR_DIM]).unsqueeze(0).to(self.device)
        with torch.no_grad():
            last_val = self.model.get_value(lidar_t).item()

        self.buffer.compute_gae(last_val, GAMMA, GAE_LAMBDA)

    # ── PPO update ────────────────────────────────────────────────────────────

    def update(self):
        """Run EPOCHS of minibatch PPO updates on the collected rollout."""
        self.model.train()

        obs_t, raw_act_t, old_lp_t, adv_t, ret_t, old_val_t = \
            self.buffer.get_tensors(self.device)

        # Normalise advantages
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        total_size = ROLLOUT_STEPS
        indices    = np.arange(total_size)

        pg_losses, vf_losses, ent_losses, clip_fracs = [], [], [], []

        for _ in range(EPOCHS):
            np.random.shuffle(indices)

            for start in range(0, total_size, MINIBATCH_SIZE):
                mb_idx = indices[start : start + MINIBATCH_SIZE]

                mb_obs     = obs_t[mb_idx, :LIDAR_DIM]   # only lidar to actor
                mb_raw_act = raw_act_t[mb_idx]
                mb_old_lp  = old_lp_t[mb_idx]
                mb_adv     = adv_t[mb_idx]
                mb_ret     = ret_t[mb_idx]
                mb_old_val = old_val_t[mb_idx]

                _, new_lp, entropy, new_val, _ = \
                    self.model.get_action_and_value(mb_obs, mb_raw_act)

                # Policy loss
                ratio      = (new_lp - mb_old_lp).exp()
                pg_loss1   = -mb_adv * ratio
                pg_loss2   = -mb_adv * ratio.clamp(1 - CLIP_EPS, 1 + CLIP_EPS)
                pg_loss    = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss (clipped)
                new_val    = new_val.squeeze(-1)
                vf_unclip  = (new_val - mb_ret) ** 2
                vf_clipped = mb_old_val + (new_val - mb_old_val).clamp(-CLIP_EPS, CLIP_EPS)
                vf_clip    = (vf_clipped - mb_ret) ** 2
                vf_loss    = 0.5 * torch.max(vf_unclip, vf_clip).mean()

                # Entropy bonus
                ent_loss   = entropy.mean()

                loss = pg_loss + VF_COEFF * vf_loss - ENT_COEFF * ent_loss

                self.optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), MAX_GRAD_NORM)
                self.optim.step()

                clip_frac = ((ratio - 1.0).abs() > CLIP_EPS).float().mean().item()
                pg_losses.append(pg_loss.item())
                vf_losses.append(vf_loss.item())
                ent_losses.append(ent_loss.item())
                clip_fracs.append(clip_frac)

        metrics = {
            "train/policy_loss"  : np.mean(pg_losses),
            "train/value_loss"   : np.mean(vf_losses),
            "train/entropy"      : np.mean(ent_losses),
            "train/clip_frac"    : np.mean(clip_fracs),
        }
        return metrics

    # ── Main training loop ────────────────────────────────────────────────────

    def train(self):
        print(f"\n{'='*60}")
        print(f"  Starting PPO training | target={TOTAL_TIMESTEPS:,} steps")
        print(f"{'='*60}\n")

        # Kick off first episode
        self.node.send_reset()
        time.sleep(1.0)

        while self.total_steps < TOTAL_TIMESTEPS:
            t_start = time.time()

            self.collect_rollout()
            metrics = self.update()

            elapsed = time.time() - t_start
            fps     = ROLLOUT_STEPS / elapsed

            # Logging
            self.writer.add_scalar("train/total_steps",    self.total_steps,   self.total_steps)
            self.writer.add_scalar("train/episodes",        self.episode_count, self.total_steps)
            self.writer.add_scalar("train/fps",             fps,                self.total_steps)
            for k, v in metrics.items():
                self.writer.add_scalar(k, v, self.total_steps)

            if len(self.ep_rewards) > 0:
                mean_r = np.mean(self.ep_rewards)
                self.writer.add_scalar("train/mean_ep_reward_20", mean_r, self.total_steps)

            print(
                f"[{self.total_steps:>8,} steps | {self.episode_count} eps] "
                f"policy_loss={metrics['train/policy_loss']:.4f}  "
                f"value_loss={metrics['train/value_loss']:.4f}  "
                f"entropy={metrics['train/entropy']:.4f}  "
                f"fps={fps:.1f}"
            )

            # Checkpoint
            if self.total_steps % SAVE_INTERVAL < ROLLOUT_STEPS:
                self.model.save(MODEL_SAVE_PATH)
                print(f"  ✓ Checkpoint saved at step {self.total_steps:,}")

        # Final save
        self.model.save(MODEL_SAVE_PATH)
        print(f"\n✅ Training complete! Model saved to: {MODEL_SAVE_PATH}")
        self.writer.close()


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    rclpy.init()
    ros_node = PPOTrainerNode()

    trainer = PPOTrainer(ros_node)

    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving model...")
        trainer.model.save(MODEL_SAVE_PATH)
    finally:
        ros_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
