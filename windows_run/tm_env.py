"""TrackMania Gymnasium environment backed by TMInterface.

This is the merged version of the original screen-capture/keyboard env. Instead of
``pydirectinput`` and guessing speed from screen motion, it uses:

- the TMInterface bridge for clean input injection and real telemetry
  (speed, checkpoints, finish),
- RoadVision pseudo-LIDAR for the 20-ray observation,
- the RuleController for HYBRID speed control: the agent (genetic policy)
  supplies steering, while throttle/brake come from the rule controller's
  real-telemetry, corner-aware logic.

The observation and action spaces match the original env so the genetic
``GeneticAgent`` (20 inputs -> 1 steering output) and its saved weights still work.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import csv
import time

import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from tm_live_agent.config import load_config
from tm_live_agent.controller import RuleController
from tm_live_agent.keyboard_bridge import ControlCommand, KeyboardBridge
try:
    from tm_live_agent.tminterface_bridge import ControlCommand as TMControlCommand
    from tm_live_agent.tminterface_bridge import TMInterfaceBridge
except Exception:
    TMControlCommand = None
    TMInterfaceBridge = None
from tm_live_agent.vision import RoadVision
from tm_live_agent.window_capture import WindowCapture

NUM_RAYS = 20


class TrackmaniaEnv(gym.Env):
    def __init__(self, config_path: str = "config/default.yaml", connect_timeout_s: float = 10.0,
                 debug: bool = False, training_throttle: bool | None = None):
        super().__init__()

        self.cfg = load_config(config_path)
        self.debug = bool(debug)
        self._training_throttle_override = training_throttle
        self.debug_window = self.cfg.get("runtime", {}).get("debug_window_name", "TMNF Evolution Debug")
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.num_rays = NUM_RAYS
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(self.num_rays,), dtype=np.float32)

        runtime = self.cfg.get("runtime", {})
        wcfg = self.cfg.get("window", {})
        evo = self.cfg.get("evolution", {})
        self.trace_enabled = bool(runtime.get("trace_enabled", False))
        self.trace_dir = Path(str(runtime.get("trace_dir", "debug_traces")))
        self.trace_max_steps = int(runtime.get("trace_max_steps", 120))
        self.keyboard_refocus_interval_steps = int(runtime.get("keyboard_refocus_interval_steps", 10))
        self._trace_file = None
        self._trace_writer = None
        self._trace_generation = 0
        self.debug_max_width = max(120, int(runtime.get("debug_window_max_width", 360)))
        self.debug_window_x = int(runtime.get("debug_window_x", 20))
        self.debug_window_y = int(runtime.get("debug_window_y", 20))
        self._debug_window_ready = False

        # Real-time control step, derived from control_hz (matches run_live_agent).
        self.dt_target = 1.0 / max(1.0, float(runtime.get("control_hz", 20)))

        # Reward / termination shaping.
        self.w_speed = float(evo.get("speed_weight", 0.02))
        self.w_center = float(evo.get("center_weight", 2.0))
        self.w_forward = float(evo.get("forward_weight", 1.0))
        self.w_progress = float(evo.get("progress_weight", 0.05))
        self.w_steer_smooth = float(evo.get("steer_smooth_weight", 0.05))
        self.checkpoint_bonus = float(evo.get("checkpoint_bonus", 50.0))
        self.finish_bonus = float(evo.get("finish_bonus", 500.0))
        self.crash_penalty = float(evo.get("crash_penalty", 25.0))
        self.offtrack_grass_penalty = float(evo.get("offtrack_grass_penalty", 75.0))
        self.grass_penalty_weight = float(evo.get("grass_penalty_weight", 3.0))
        self.offtrack_grass_ratio = float(evo.get("offtrack_grass_ratio", 0.22))
        self.offtrack_grass_min_confidence = float(evo.get("offtrack_grass_min_confidence", 0.020))
        self.offtrack_grass_patience_steps = int(evo.get("offtrack_grass_patience_steps", 6))
        self.offtrack_grass_grace_steps = int(evo.get("offtrack_grass_grace_steps", 45))
        self.wall_touch_threshold = float(evo.get("wall_touch_threshold", 0.05))
        self.wall_reset_threshold = float(evo.get("wall_reset_threshold", -1.0))
        self.wall_danger_threshold = float(evo.get("wall_danger_threshold", 0.16))
        self.wall_danger_step_penalty_scale = float(evo.get("wall_danger_step_penalty_scale", 0.08))
        self.wall_touch_grace_steps = int(evo.get("wall_touch_grace_steps", 8))
        self.wall_touch_forward_angle = float(evo.get("wall_touch_forward_angle", 35.0))
        self.offtrack_patience = int(evo.get("offtrack_confidence_patience", 20))
        self.stuck_vision_patience_s = float(evo.get("stuck_vision_patience_s", -1.0))
        self.respawn_wait_s = float(evo.get("respawn_wait_s", 4.0))
        self.reset_neutral_wait_s = float(evo.get("reset_neutral_wait_s", 0.25))
        self.min_confidence = float(self.cfg.get("controller", {}).get("min_confidence", 0.035))
        self.rule_steer_weight = float(evo.get("rule_steer_weight", 0.45))
        self.agent_steer_weight = float(evo.get("agent_steer_weight", 0.08))
        self.steer_rate_limit = float(evo.get("steer_rate_limit", 0.07))
        self.steer_deadzone = float(evo.get("assist_steer_deadzone", 0.08))
        self.training_max_throttle = float(evo.get("training_max_throttle", 1.0))
        self.training_min_throttle = float(evo.get("training_min_throttle", 0.62))
        self.training_uncertain_throttle = float(evo.get("training_uncertain_throttle", 0.55))
        self.training_pin_throttle = bool(evo.get("training_pin_throttle", False))
        self.steer_sign = -1.0 if bool(evo.get("invert_steering", False)) else 1.0
        self.reverse_recovery_enabled = bool(evo.get("reverse_recovery_enabled", True))
        self.reverse_front_clearance_threshold = float(evo.get("reverse_front_clearance_threshold", 0.18))
        self.reverse_wall_threshold = float(evo.get("reverse_wall_threshold", 0.08))
        self.reverse_max_speed_kmh = float(evo.get("reverse_max_speed_kmh", 3.0))
        self.reverse_after_distance_m = float(evo.get("reverse_after_distance_m", 2.0))
        self.reverse_after_steps = int(evo.get("reverse_after_steps", 80))
        self.reverse_blocked_patience_steps = int(evo.get("reverse_blocked_patience_steps", 24))
        self.reverse_no_progress_patience_steps = int(evo.get("reverse_no_progress_patience_steps", 35))
        self.reverse_steps = int(evo.get("reverse_steps", 18))
        self.reverse_forward_steps = int(evo.get("reverse_forward_steps", 18))
        self.reverse_max_attempts = int(evo.get("reverse_max_attempts", 2))
        self.reverse_steer = float(evo.get("reverse_steer", 0.65))
        self.reverse_brake_duty = float(evo.get("reverse_brake_duty", 0.45))
        self.wrong_way_enabled = bool(evo.get("wrong_way_enabled", True))
        self.wrong_way_recovery_enabled = bool(evo.get("wrong_way_recovery_enabled", False))
        self.wrong_way_speed_kmh = float(evo.get("wrong_way_speed_kmh", 8.0))
        self.wrong_way_dot_threshold = float(evo.get("wrong_way_dot_threshold", -0.25))
        self.wrong_way_patience_steps = int(evo.get("wrong_way_patience_steps", 3))
        self.wrong_way_penalty = float(evo.get("wrong_way_penalty", 12.0))
        # During training, keep the throttle on so the GA can learn steering. The
        # conservative rule throttle refuses to accelerate on marginal vision and
        # stalls the car. Set evolution.training_throttle: false to use rule throttle.
        # A constructor override (e.g. the completion-run script) takes precedence.
        if self._training_throttle_override is None:
            self.training_throttle = bool(evo.get("training_throttle", True))
        else:
            self.training_throttle = bool(self._training_throttle_override)

        # Connect the best available bridge. TMInterface gives speed, checkpoints,
        # finish, and position, which makes the reward learn "fast" instead of
        # only "survived". Keyboard fallback still works for vision-only driving.
        self.command_cls = ControlCommand
        bridge_mode = str(runtime.get("bridge", "auto")).lower()
        use_tm = bridge_mode in {"auto", "tminterface"} and TMInterfaceBridge is not None
        if use_tm:
            self.bridge = TMInterfaceBridge(server_name=runtime.get("server_name", "TMInterface0"))
            self.bridge.start()
            if self.bridge.wait_until_connected(timeout_s=connect_timeout_s):
                self.command_cls = TMControlCommand
                self.bridge_name = "TMInterface"
            elif bridge_mode == "tminterface":
                raise RuntimeError(
                    "Could not connect to TMInterface. Launch TMNF through TMInterface 1.4.3 first."
                )
            else:
                self.bridge.release()
                self.bridge = KeyboardBridge()
                self.bridge.start()
                self.bridge_name = "keyboard"
        else:
            self.bridge = KeyboardBridge()
            self.bridge.start()
            self.bridge_name = "keyboard"

        print(f"[env] Control bridge: {self.bridge_name}")
        self.has_real_telemetry = self.bridge_name == "TMInterface"
        if not self.has_real_telemetry:
            print("[env] WARNING: keyboard bridge has no telemetry and may not move TMNF. Use TMInterface for training.")

        # Perception + hybrid speed controller (reused from the live agent).
        self.capture = WindowCapture(
            title_substring=wcfg.get("title_substring", "TmForever"),
            crop=(
                float(wcfg.get("crop_left", 0.0)),
                float(wcfg.get("crop_top", 0.0)),
                float(wcfg.get("crop_right", 1.0)),
                float(wcfg.get("crop_bottom", 1.0)),
            ),
        )
        self.capture.focus()
        self.vision = RoadVision(self.cfg)
        self.rule = RuleController(self.cfg)

        # Per-episode tracking.
        self._low_conf_steps = 0
        self._low_fc_steps = 0
        self._grass_steps = 0
        self._last_vis = None
        self._last_telem = None
        self._ep_step = 0
        self._last_action = 0.0
        self._last_checkpoint = 0
        self._last_position = None
        self._last_delta = None
        self._track_forward = None
        self._wrong_way_steps = 0
        self._blocked_steps = 0
        self._no_progress_steps = 0
        self._reverse_steps_left = 0
        self._forward_escape_steps_left = 0
        self._recovery_attempts = 0
        self._reverse_phase = 0
        self._distance_m = 0.0
        self._best_race_time_ms = 0

    def _start_trace(self) -> None:
        self._close_trace()
        if not self.trace_enabled:
            return
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        path = self.trace_dir / f"gen_{self._trace_generation:05d}.csv"
        self._trace_file = path.open("w", newline="", encoding="utf-8")
        self._trace_writer = csv.DictWriter(
            self._trace_file,
            fieldnames=[
                "generation", "step", "bridge", "confidence", "front_clearance",
                "grass_ratio", "wall_distance", "forward_wall_distance",
                "road_center_error", "best_ray_error", "agent_steer",
                "rule_steer", "raw_steer", "sent_steer", "accelerate",
                "brake", "speed_kmh", "progress_m", "distance_m",
                "wrong_way", "reward", "end_reason",
            ],
        )
        self._trace_writer.writeheader()
        print(f"[TRACE] Recording {path}")

    def _write_trace(self, row: dict) -> None:
        if self._trace_writer is None or self._ep_step > self.trace_max_steps:
            return
        self._trace_writer.writerow(row)
        if self._trace_file is not None:
            self._trace_file.flush()

    def _close_trace(self) -> None:
        if self._trace_file is not None:
            self._trace_file.close()
        self._trace_file = None
        self._trace_writer = None

    def _rays_to_obs(self, vis) -> np.ndarray:
        """Take ray distances as a fixed-length [0,1] observation (clamp/pad to num_rays)."""
        dists = [float(r.distance_frac) for r in vis.rays[: self.num_rays]]
        if len(dists) < self.num_rays:
            # Pad with 1.0 (treat missing rays as "open") so the policy size is stable.
            dists += [1.0] * (self.num_rays - len(dists))
        return np.clip(np.array(dists, dtype=np.float32), 0.0, 1.0)

    def _render(self, vis) -> None:
        """Show the OpenCV vision overlay (road mask + rays). Off unless --debug.

        Keep this window OFF the TMNF window, or the capture will photograph it.
        """
        if not self.debug:
            return
        view = vis.debug_bgr
        if view.shape[1] > self.debug_max_width:
            scale = self.debug_max_width / view.shape[1]
            view = cv2.resize(view, (self.debug_max_width, int(view.shape[0] * scale)))
        if not self._debug_window_ready:
            cv2.namedWindow(self.debug_window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.debug_window, view.shape[1], view.shape[0])
            cv2.moveWindow(self.debug_window, self.debug_window_x, self.debug_window_y)
            self._debug_window_ready = True
        cv2.imshow(self.debug_window, view)
        cv2.waitKey(1)

    def _observe(self):
        frame = self.capture.grab()
        vis = self.vision.process(frame)
        telem = self.bridge.get_telemetry()
        self._last_vis = vis
        self._last_telem = telem
        self._render(vis)
        return self._rays_to_obs(vis), vis, telem

    def step(self, action):
        self._ep_step += 1
        agent_steer = float(np.clip(action[0], -1.0, 1.0))

        # The rule controller follows the visible road center; the genetic policy adds trim.
        # This keeps the car from driving along a wall while the GA is still near-zero.
        cmd, ctrl_dbg = self.rule.compute(self._last_vis, self.bridge.get_telemetry(), active=True)
        rule_steer = float(np.clip(cmd.steer, -1.0, 1.0))
        raw_steer = float(np.clip(
            self.rule_steer_weight * rule_steer + self.agent_steer_weight * agent_steer,
            -1.0,
            1.0,
        ))
        raw_steer = self._soft_deadzone(raw_steer, self.steer_deadzone)
        if self.steer_rate_limit > 0.0:
            steer_delta = float(np.clip(
                raw_steer - self._last_action,
                -self.steer_rate_limit,
                self.steer_rate_limit,
            ))
            steer = float(np.clip(self._last_action + steer_delta, -1.0, 1.0))
        else:
            steer = raw_steer
        
        if self.training_throttle:
            # Keep it moving, but slow down when steering hard or vision gets shaky.
            accelerate = self._training_throttle(raw_steer)
        else:
            accelerate = cmd.accelerate

        brake = False
        recovery_mode = ""
        if not self.reverse_recovery_enabled:
            self._reverse_steps_left = 0
            self._forward_escape_steps_left = 0
        elif self._reverse_steps_left > 0:
            recovery_mode = "reverse"
            steer = self._recovery_steer(self._last_vis, fallback=steer)
            accelerate = 0.0
            brake = self._reverse_brake_on()
            self._reverse_steps_left -= 1
            if self._reverse_steps_left <= 0:
                self._forward_escape_steps_left = self.reverse_forward_steps
        elif self._forward_escape_steps_left > 0:
            recovery_mode = "escape_forward"
            steer = -self._recovery_steer(self._last_vis, fallback=steer)
            accelerate = 1.0
            brake = False
            self._forward_escape_steps_left -= 1

        steer_to_send = float(np.clip(self.steer_sign * steer, -1.0, 1.0))
        cmd = self.command_cls(steer=steer_to_send, accelerate=float(accelerate), brake=brake)
        if (
            self.bridge_name == "keyboard"
            and self.keyboard_refocus_interval_steps > 0
            and self._ep_step % self.keyboard_refocus_interval_steps == 1
        ):
            self.capture.focus()
        self.bridge.set_active(True)
        self.bridge.set_command(cmd)

        time.sleep(self.dt_target)

        obs, vis, telem = self._observe()

        wall_distance = float(np.min(obs))
        forward_wall_distance = self._forward_wall_distance(vis)
        forward_vision = float(vis.front_clearance)
        grass_ratio = self._grass_ratio(vis)
        speed_kmh = max(0.0, float(getattr(telem, "speed_kmh", 0.0)))
        checkpoint_current = int(getattr(telem, "checkpoint_current", 0))
        race_time_ms = max(0, int(getattr(telem, "race_time_ms", 0)))
        finished = bool(getattr(telem, "finished", False))

        progress_m, wrong_way = self._estimate_progress_m(telem, speed_kmh)
        self._distance_m += max(0.0, progress_m)
        if race_time_ms > self._best_race_time_ms:
            self._best_race_time_ms = race_time_ms

        blocked_now = (
            forward_vision < self.reverse_front_clearance_threshold
            or forward_wall_distance < self.reverse_wall_threshold
        )
        if blocked_now and speed_kmh <= self.reverse_max_speed_kmh:
            self._blocked_steps += 1
        else:
            self._blocked_steps = 0

        if (
            self.has_real_telemetry
            and self._distance_m >= self.reverse_after_distance_m
            and speed_kmh <= self.reverse_max_speed_kmh
            and progress_m <= 0.02
        ):
            self._no_progress_steps += 1
        else:
            self._no_progress_steps = 0

        recovery_allowed = (
            self._distance_m >= self.reverse_after_distance_m
            or self._ep_step >= self.reverse_after_steps
        )
        blocked_ahead = (
            self.reverse_recovery_enabled
            and self._ep_step > self.wall_touch_grace_steps
            and recovery_allowed
            and (
                self._blocked_steps >= self.reverse_blocked_patience_steps
                or self._no_progress_steps >= self.reverse_no_progress_patience_steps
            )
        )
        if wrong_way:
            self._wrong_way_steps += 1
        else:
            self._wrong_way_steps = 0
        wrong_way_recovery = (
            self.reverse_recovery_enabled
            and self.wrong_way_recovery_enabled
            and self.wrong_way_enabled
            and self._wrong_way_steps >= self.wrong_way_patience_steps
        )
        failed_recovery = False
        if (blocked_ahead or wrong_way_recovery) and self._reverse_steps_left <= 0:
            if self._recovery_attempts >= self.reverse_max_attempts:
                failed_recovery = True
            else:
                self._recovery_attempts += 1
                self._reverse_steps_left = self.reverse_steps
                self._forward_escape_steps_left = 0
                self._reverse_phase = 0
                self._blocked_steps = 0
                self._no_progress_steps = 0
                recovery_mode = "wrong_way" if wrong_way_recovery else "blocked"

        # Reward the behavior we actually want: fast progress while staying on the light grey road.
        # With real telemetry this uses speed/checkpoints; with keyboard-only fallback it still
        # learns from vision safety and a small time-alive signal.
        wall_safety = np.clip(
            (wall_distance - self.wall_touch_threshold)
            / max(1e-6, self.wall_danger_threshold - self.wall_touch_threshold),
            0.0,
            1.0,
        )
        danger_penalty = (1.0 - wall_safety) * self.crash_penalty * self.wall_danger_step_penalty_scale
        grass_penalty = grass_ratio * self.grass_penalty_weight
        steer_change = abs(steer - self._last_action)
        reward = (
            0.2  # small survival baseline; progress and clean driving matter more.
            + wall_safety * self.w_center
            + forward_vision * self.w_forward
            + speed_kmh * self.w_speed
            + progress_m * self.w_progress
            - danger_penalty
            - grass_penalty
            - steer_change * self.w_steer_smooth
        )
        if wrong_way:
            reward -= self.wrong_way_penalty
        self._last_action = steer

        if checkpoint_current > self._last_checkpoint:
            reward += self.checkpoint_bonus * (checkpoint_current - self._last_checkpoint)
            self._last_checkpoint = checkpoint_current

        if finished:
            reward += self.finish_bonus
            done = True
            end_reason = "finished"
        else:
            done = False
            end_reason = ""

        if not done and failed_recovery:
            reward -= self.crash_penalty * 2.0
            done = True
            end_reason = "stuck_failed_recovery"
            print("[STUCK] Could not free the car; resetting.")

        if not done and self.wrong_way_enabled and self._wrong_way_steps >= self.wrong_way_patience_steps:
            reward -= self.crash_penalty
            done = True
            end_reason = "wrong_way"
            print("[WRONG-WAY] Moving backwards on the track; resetting.")

        if not done and self._ep_step >= self.offtrack_grass_grace_steps:
            if grass_ratio >= self.offtrack_grass_ratio and vis.confidence <= self.offtrack_grass_min_confidence:
                self._grass_steps += 1
            else:
                self._grass_steps = 0
            if self._grass_steps >= self.offtrack_grass_patience_steps:
                reward -= self.offtrack_grass_penalty
                done = True
                end_reason = "offtrack_grass"
                print("[OFF-TRACK] Mostly green grass/no grey road; resetting.")

        # Vision rays can briefly read zero at the start line or over the car body.
        # Penalize low clearance above, but only reset on wall touch if explicitly enabled.
        if (
            not done
            and self.wall_reset_threshold >= 0.0
            and self._ep_step > self.wall_touch_grace_steps
            and forward_wall_distance < self.wall_reset_threshold
        ):
            reward -= self.crash_penalty * 2.0
            done = True
            end_reason = "wall_touch"
            print("[CRASH] Touched the wall; resetting.")

        # Stuck detection (Vision-based): if front clearance is near zero
        if forward_vision < 0.15:
            self._low_fc_steps += 1
        else:
            self._low_fc_steps = 0
            
        if (
            not done
            and self.stuck_vision_patience_s >= 0.0
            and self._low_fc_steps > int(self.stuck_vision_patience_s / self.dt_target)
        ):
            reward -= self.crash_penalty
            done = True
            end_reason = "stuck_vision"
            print("[STUCK] Blocked by wall; resetting.")

        # Off-track: vision confidence collapsed for a sustained window.
        if not done:
            if vis.confidence < self.min_confidence:
                self._low_conf_steps += 1
            else:
                self._low_conf_steps = 0
            if self._low_conf_steps >= self.offtrack_patience:
                reward -= self.crash_penalty
                done = True
                end_reason = "offtrack"
                print("[OFF-TRACK] Lost the road; resetting.")

        if done and self.debug:
            # Save the exact frame and debug view of what it saw when it crashed
            cv2.imwrite("latest_crash_raw.jpg", vis.frame_bgr)
            cv2.imwrite("latest_crash_debug.jpg", vis.debug_bgr)
            print("ðŸ“¸ Saved crash screenshots to latest_crash_raw.jpg and latest_crash_debug.jpg")

        if self._ep_step == 50 and self.debug:
            cv2.imwrite("mid_drive_raw.jpg", vis.frame_bgr)
            cv2.imwrite("mid_drive_debug.jpg", vis.debug_bgr)
            print("ðŸ“¸ Saved mid-drive screenshots to mid_drive_raw.jpg!")

        if self.debug and self._ep_step % 5 == 0:
            print(
                f"[dbg] conf={vis.confidence:.3f} front={vis.front_clearance:.2f} "
                f"grass={grass_ratio:.2f} wall={wall_distance:.2f} fwall={forward_wall_distance:.2f} "
                f"ctr={ctrl_dbg.road_center_error:+.2f} ray={ctrl_dbg.best_ray_error:+.2f} "
                f"aSteer={agent_steer:+.2f} rSteer={rule_steer:+.2f} raw={raw_steer:+.2f} steer={steer_to_send:+.2f} "
                f"spd={speed_kmh:.1f} dist={self._distance_m:.1f} acc={accelerate:.2f} brk={int(brake)} "
                f"prog={progress_m:+.2f} ww={int(wrong_way)} rev={self._reverse_steps_left} "
                f"fwdEsc={self._forward_escape_steps_left} att={self._recovery_attempts} "
                f"blk={self._blocked_steps} np={self._no_progress_steps} mode={recovery_mode or 'drive'} "
                f"rw={reward:+.2f}"
            )

        self._write_trace({
            "generation": self._trace_generation,
            "step": self._ep_step,
            "bridge": self.bridge_name,
            "confidence": f"{vis.confidence:.6f}",
            "front_clearance": f"{vis.front_clearance:.6f}",
            "grass_ratio": f"{grass_ratio:.6f}",
            "wall_distance": f"{wall_distance:.6f}",
            "forward_wall_distance": f"{forward_wall_distance:.6f}",
            "road_center_error": f"{ctrl_dbg.road_center_error:.6f}",
            "best_ray_error": f"{ctrl_dbg.best_ray_error:.6f}",
            "agent_steer": f"{agent_steer:.6f}",
            "rule_steer": f"{rule_steer:.6f}",
            "raw_steer": f"{raw_steer:.6f}",
            "sent_steer": f"{steer_to_send:.6f}",
            "accelerate": f"{float(accelerate):.6f}",
            "brake": int(bool(brake)),
            "speed_kmh": f"{speed_kmh:.6f}",
            "progress_m": f"{progress_m:.6f}",
            "distance_m": f"{self._distance_m:.6f}",
            "wrong_way": int(bool(wrong_way)),
            "reward": f"{reward:.6f}",
            "end_reason": end_reason,
        })

        return obs, reward, done, False, self._info(end_reason, telem)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        print("[RESET] New generation: neutral inputs, respawn to start line.")
        self._trace_generation += 1
        self._start_trace()
        self.bridge.release()
        time.sleep(max(0.0, self.reset_neutral_wait_s))
        self.rule.reset()
        self.vision.reset_smoothing()
        self.capture.focus()
        time.sleep(0.10)
        self.bridge.respawn()
        self._wait_for_green_light()
        self.capture.focus()

        self._low_conf_steps = 0
        self._low_fc_steps = 0
        self._grass_steps = 0
        self._ep_step = 0
        self._last_action = 0.0
        self._last_checkpoint = 0
        self._last_position = None
        self._last_delta = None
        self._track_forward = None
        self._wrong_way_steps = 0
        self._blocked_steps = 0
        self._no_progress_steps = 0
        self._reverse_steps_left = 0
        self._forward_escape_steps_left = 0
        self._recovery_attempts = 0
        self._reverse_phase = 0
        self._distance_m = 0.0
        self._best_race_time_ms = 0

        self.bridge.set_active(True)
        obs, _, telem = self._observe()
        self._last_checkpoint = int(getattr(telem, "checkpoint_current", 0))
        self._last_position = self._telemetry_position(telem)
        return obs, {}

    def _telemetry_position(self, telem) -> np.ndarray | None:
        pos = getattr(telem, "position", None)
        if pos is None:
            return None
        try:
            arr = np.array(pos, dtype=np.float32)
        except Exception:
            return None
        if arr.shape != (3,) or not np.all(np.isfinite(arr)) or np.allclose(arr, 0.0):
            return None
        return arr

    def _estimate_progress_m(self, telem, speed_kmh: float) -> tuple[float, bool]:
        """Estimate useful progress for reward/logging.

        Prefer telemetry position deltas. If the keyboard-only bridge is active and
        telemetry is unavailable, fall back to speed integration when speed exists.
        """
        pos = self._telemetry_position(telem)
        if pos is not None:
            if self._last_position is None:
                self._last_position = pos
                return 0.0, False
            delta_vec = pos - self._last_position
            delta = float(np.linalg.norm(delta_vec))
            self._last_position = pos
            self._last_delta = delta_vec
            # Ignore respawn/teleport jumps so a reset is not rewarded as progress.
            if delta <= 1e-4 or delta >= 80.0:
                return 0.0, False

            direction = delta_vec / max(delta, 1e-6)
            if self._track_forward is None and speed_kmh >= self.wrong_way_speed_kmh:
                self._track_forward = direction
                return delta, False
            if self._track_forward is None:
                return delta, False

            signed_progress = float(np.dot(delta_vec, self._track_forward))
            dot = float(np.dot(direction, self._track_forward))
            wrong_way = (
                self.wrong_way_enabled
                and speed_kmh >= self.wrong_way_speed_kmh
                and dot < self.wrong_way_dot_threshold
            )
            if not wrong_way and signed_progress > 0.05:
                # Slowly follow the actual course direction as the road bends.
                blend = 0.04
                updated = (1.0 - blend) * self._track_forward + blend * direction
                norm = float(np.linalg.norm(updated))
                if norm > 1e-6:
                    self._track_forward = updated / norm
            return signed_progress, wrong_way
        if speed_kmh > 0.0:
            return (speed_kmh / 3.6) * self.dt_target, False
        return 0.0, False

    def _soft_deadzone(self, value: float, deadzone: float) -> float:
        """Suppress tiny steering corrections, then rescale the remaining range."""
        deadzone = float(np.clip(deadzone, 0.0, 0.95))
        value = float(np.clip(value, -1.0, 1.0))
        mag = abs(value)
        if mag <= deadzone:
            return 0.0
        scaled = (mag - deadzone) / max(1e-6, 1.0 - deadzone)
        return float(np.sign(value) * scaled)

    def _training_throttle(self, steer: float) -> float:
        """Learner throttle: full power on straights, still enough gas uphill in turns."""
        if self.training_pin_throttle:
            return float(np.clip(self.training_max_throttle, 0.0, 1.0))

        turn = float(np.clip(abs(steer), 0.0, 1.0))
        throttle = self.training_max_throttle - turn * (self.training_max_throttle - self.training_min_throttle)
        vis = self._last_vis
        if vis is not None and vis.confidence < self.min_confidence * 1.2:
            throttle = min(throttle, self.training_uncertain_throttle)
        return float(np.clip(throttle, 0.0, 1.0))

    def _forward_wall_distance(self, vis) -> float:
        """Closest ray distance in the forward cone used for crash termination."""
        cone = [
            float(r.distance_frac)
            for r in vis.rays
            if abs(float(r.angle_deg)) <= self.wall_touch_forward_angle
        ]
        if not cone:
            return float(vis.front_clearance)
        return float(np.min(cone))

    def _grass_ratio(self, vis) -> float:
        """Fraction of the current ROI that looks like saturated green grass."""
        roi = getattr(vis, "roi_bgr", None)
        if roi is None or roi.size == 0:
            return 0.0
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        vcfg = self.cfg.get("vision", {})
        green = (
            (h >= int(vcfg.get("green_hue_lo", 35)))
            & (h <= int(vcfg.get("green_hue_hi", 95)))
            & (s >= int(vcfg.get("green_min_saturation", 45)))
            & (v >= int(vcfg.get("green_min_value", 35)))
        )
        return float(np.count_nonzero(green) / max(1, green.size))

    def _recovery_steer(self, vis, fallback: float) -> float:
        """Steer while reversing toward the most open side of the visible road."""
        if vis is None or not getattr(vis, "rays", None):
            return float(np.clip(-fallback, -self.reverse_steer, self.reverse_steer))
        open_dir = np.sign(float(vis.best_ray_error))
        if abs(float(vis.best_ray_error)) < 0.10:
            open_dir = -np.sign(fallback) if abs(fallback) > 0.05 else 1.0
        return float(np.clip(open_dir * self.reverse_steer, -1.0, 1.0))

    def _reverse_brake_on(self) -> bool:
        """Pulse reverse/brake so recovery backs up slowly instead of flooring it."""
        self._reverse_phase = (self._reverse_phase + 1) % 20
        duty = float(np.clip(self.reverse_brake_duty, 0.05, 1.0))
        return self._reverse_phase < int(round(20 * duty))

    def _info(self, end_reason: str, telem) -> dict:
        race_time_ms = max(self._best_race_time_ms, max(0, int(getattr(telem, "race_time_ms", 0))))
        return {
            "end_reason": end_reason,
            "race_time_s": race_time_ms / 1000.0,
            "distance_m": self._distance_m,
            "checkpoint_current": int(getattr(telem, "checkpoint_current", self._last_checkpoint)),
            "checkpoint_target": int(getattr(telem, "checkpoint_target", 0)),
            "finished": bool(getattr(telem, "finished", False)),
            "steps": self._ep_step,
        }

    def _wait_for_green_light(self) -> None:
        """Wait for the TrackMania '3, 2, 1, GO' countdown to finish."""
        time.sleep(self.respawn_wait_s + 0.5)

    def close(self):
        try:
            self.bridge.release()
        except Exception:
            pass
        if self.debug:
            cv2.destroyAllWindows()
        self._close_trace()
