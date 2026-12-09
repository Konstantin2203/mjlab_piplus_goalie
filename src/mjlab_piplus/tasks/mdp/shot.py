"""Shot command: automatic shots on goal for training the goalie.

The ball is placed on a half circle around the goal center at a random angle and distance
and launched towards a random point on the goal line at a random speed.

The goalie gets no command, so the policy learns nothing about target or
speed in advance, so it only sees the ball through ``shot_ball_state`` like
it would see it via a camera (Lags are currently not being used).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from mjlab_piplus.tasks.mdp.goalie import ball_saved, goal_conceded

from mjlab_piplus.objects import BALL_RADIUS

if TYPE_CHECKING:
  import viser
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer

# Speed groups for the save rate by shot speed (m/s)
SPEED_BINS = {"slow": (0.0, 3.0), "medium": (3.0, 4.5), "fast": (4.5, 100.0)}

# Angle groups for the save rate by shot angle 
ANGLE_BINS = {"left": (0.0, 60.0), "front": (60.0, 120.0), "right": (120.0, 180.1)}

__all__ = [
  "ShotCommand",
  "ShotCommandCfg",
  "shot_ball_state",
]


class ShotCommand(CommandTerm):
  cfg: ShotCommandCfg

  def __init__(self, cfg: ShotCommandCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    self.ball: Entity = env.scene[cfg.ball_entity_name]

    # Initializing by creating tensors
    self.ball_pos_w = torch.zeros(self.num_envs, 2, device=self.device)
    self.ball_pos_b = torch.zeros(self.num_envs, 2, device=self.device)
    self.ball_vel_b = torch.zeros(self.num_envs, 2, device=self.device)

    self.target_y = torch.zeros(self.num_envs, device=self.device)
    self.shot_speed = torch.zeros(self.num_envs, device=self.device)
    self.shot_angle = torch.zeros(self.num_envs, device=self.device)

    self._pending_place = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )

    self._wrote = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self._wrote_pos = torch.zeros(self.num_envs, 2, device=self.device)
    self._wrote_vel = torch.zeros(self.num_envs, 2, device=self.device)

    self.metrics["shots"] = torch.zeros(self.num_envs, device=self.device)
    for name in ("ball_saved", "goal_conceded"):
      self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

    for name in SPEED_BINS:
      self.metrics[f"shots_{name}"] = torch.zeros(self.num_envs, device=self.device)
      self.metrics[f"saved_{name}"] = torch.zeros(self.num_envs, device=self.device)

    for name in ANGLE_BINS:
      self.metrics[f"shots_{name}"] = torch.zeros(self.num_envs, device=self.device)
      self.metrics[f"saved_{name}"] = torch.zeros(self.num_envs, device=self.device)

    self._gui_enabled: viser.GuiCheckboxHandle | None = None
    self._gui_angle: viser.GuiSliderHandle | None = None
    self._gui_distance: viser.GuiSliderHandle | None = None
    self._gui_target: viser.GuiSliderHandle | None = None
    self._gui_speed: viser.GuiSliderHandle | None = None
    self._gui_get_env_idx: Callable[[], int] | None = None
    self._shoot_requested = False

  # Command for the goalie (empty on purpose because he should just see the ball through
  # shot_ball_state)
  @property
  def command(self) -> torch.Tensor:
    return torch.zeros(self.num_envs, 0, device=self.device)

  # Combines position and velocity of the ball into a tensor (4 columns)
  @property
  def ball_state_b(self) -> torch.Tensor:
    return torch.cat([self.ball_pos_b, self.ball_vel_b], dim=1)

  # Teleports ball to position with velocity
  def _write_ball(
    self, env_ids: torch.Tensor, pos_xy: torch.Tensor, vel_xy: torch.Tensor
  ) -> None:
    if len(env_ids) == 0:
      return
    r = self.cfg.ball_radius
    state = torch.zeros(len(env_ids), 13, device=self.device)
    state[:, :2] = pos_xy  # every line, columns 0 and 1
    state[:, 2] = r  # every line, column 2
    state[:, 3] = 1.0  # every line, column 3 (not turned)
    state[:, 7:9] = vel_xy  # ..., columns 7 and 8
    state[:, 10] = -vel_xy[:, 1] / r  # ..., column 10 (Turning speed of the Ball)
    state[:, 11] = vel_xy[:, 0] / r  # ..., column 11 (e.g. 10)
    self.ball.write_root_state_to_sim(state, env_ids)
    self._wrote[env_ids] = True
    self._wrote_pos[env_ids] = pos_xy
    self._wrote_vel[env_ids] = vel_xy

  # Creates a new shot for envs
  def _apply_pending_placement(self) -> None:
    env_ids = self._pending_place.nonzero().flatten()  # List of envs that need a shot
    if len(env_ids) == 0:
      return
    n = len(env_ids)  # Number of shots
    origin = self._env.scene.env_origins[env_ids, :2]  # Center of each needed env

    dist = torch.empty(n, device=self.device).uniform_(*self.cfg.distance_range)
    angle = torch.deg2rad(torch.empty(n, device=self.device).uniform_(*self.cfg.angle_range))
    start = torch.stack([self.cfg.goal_x + dist * torch.sin(angle), dist * torch.cos(angle)], dim=1)

    target_y = torch.empty(n, device=self.device).uniform_(*self.cfg.target_y_range)
    speed = torch.empty(n, device=self.device).uniform_(*self.cfg.speed_range)

    self._apply_gui_shot(env_ids, start, target_y, speed)

    target = torch.stack([torch.full_like(target_y, self.cfg.goal_x), target_y], dim=1)

    direction = target - start
    direction = direction / torch.norm(
      direction, dim=1, keepdim=True
    )  # Dividing through vectors lenght to keep direction but get length 1
    vel = direction * speed.unsqueeze(1)

    self._write_ball(env_ids, origin + start, vel)
    self.target_y[env_ids] = target_y
    self.shot_speed[env_ids] = speed
    self.shot_angle[env_ids] = torch.rad2deg(angle)
    self.metrics["shots"][env_ids] += 1.0
    self._pending_place[env_ids] = False

  # Called if new command is needed in some envs
  def _resample_command(self, env_ids: torch.Tensor) -> None:
    self._pending_place[env_ids] = True

  # Runs through every control step, reads ball state and converts into robot frame
  def _update_command(self) -> None:
    if self._shoot_requested:
      self._shoot_requested = False
      if self._gui_active():
        assert self._gui_get_env_idx is not None
        self._pending_place[self._gui_get_env_idx()] = True

    self._apply_pending_placement()

    pos_w = self.ball.data.root_link_pos_w[:, :2]
    vel_w = self.ball.data.root_link_lin_vel_w[:, :2]
    if bool(self._wrote.any()):
      fresh = self._wrote.unsqueeze(1)
      pos_w = torch.where(fresh, self._wrote_pos, pos_w)
      vel_w = torch.where(fresh, self._wrote_vel, vel_w)
      self._wrote[:] = False
    self.ball_pos_w = pos_w

    base_xy = self.robot.data.root_link_pos_w[:, :2]
    heading = self.robot.data.heading_w
    cos_h, sin_h = torch.cos(heading), torch.sin(heading)
    delta = pos_w - base_xy  # Vektor robot to ball
    # x becomes direction of robot
    self.ball_pos_b = torch.stack(
      [
        cos_h * delta[:, 0] + sin_h * delta[:, 1],
        -sin_h * delta[:, 0] + cos_h * delta[:, 1],
      ],
      dim=1,
    )
    # velocity from robots perspective
    self.ball_vel_b = torch.stack(
      [
        cos_h * vel_w[:, 0] + sin_h * vel_w[:, 1],
        -sin_h * vel_w[:, 0] + cos_h * vel_w[:, 1],
      ],
      dim=1,
    )

  def _update_metrics(self) -> None:
    env = self._env
    # Skip the first steps of an episode because the ball may be where the last ep left it
    valid = env.episode_length_buf > 2
    self.metrics["ball_saved"][:] = torch.maximum(
      self.metrics["ball_saved"], (ball_saved(env) & valid).float()
    )
    self.metrics["goal_conceded"][:] = torch.maximum(
      self.metrics["goal_conceded"], (goal_conceded(env) & valid).float()
    )
    
    # Save rate by shot speed: saved_/ shots in W&B
    for name, (low, high) in SPEED_BINS.items():
      in_bin = ((self.shot_speed >= low) & (self.shot_speed < high) & valid).float()
      self.metrics[f"shots_{name}"][:] = torch.maximum(self.metrics[f"shots_{name}"], in_bin)
      self.metrics[f"saved_{name}"][:] = torch.maximum(
        self.metrics[f"saved_{name}"], in_bin * self.metrics["ball_saved"]
      )

    for name, (low, high) in ANGLE_BINS.items():
      in_bin = ((self.shot_angle >= low) & (self.shot_angle < high) & valid).float()
      self.metrics[f"shots_{name}"][:] = torch.maximum(self.metrics[f"shots_{name}"], in_bin)
      self.metrics[f"saved_{name}"][:] = torch.maximum(
      self.metrics[f"saved_{name}"], in_bin * self.metrics["ball_saved"]
      )

  def create_gui(
    self,
    name: str,
    server: "viser.ViserServer",
    get_env_idx: Callable[[], int],
    on_change: Callable[[], None] | None = None,
    request_action: Callable[[str, Any], None] | None = None,
  ) -> None:
    """Sliders for a hand-made shot in the viewer."""
    del on_change, request_action
    with server.gui.add_folder(name.capitalize()):
      self._gui_enabled = server.gui.add_checkbox("Enable", initial_value=False)
      # Where the ball starts: position on a half circle around the goal center.
      # 0 deg = on the +y side, 90 deg = straight in front, 180 deg = on the -y side.
      self._gui_angle = server.gui.add_slider(
        "shot_angle", min=0.0, max=180.0, step=10.0, initial_value=90.0
      )
      # How far from the goal center the ball starts (radius of the half circle).
      self._gui_distance = server.gui.add_slider(
        "shot_distance", min=1.5, max=8.0, step=0.1, initial_value=3.0
      )
      # Where the ball goes: y on the goal line (posts at +-0.9 m).
      self._gui_target = server.gui.add_slider(
        "shot_target", min=-2.0, max=2.0, step=0.1, initial_value=0.0
      )
      self._gui_speed = server.gui.add_slider(
        "shot_speed", min=1.0, max=10.0, step=0.5, initial_value=3.0
      )
      for handle in (
        self._gui_angle,
        self._gui_distance,
        self._gui_target,
        self._gui_speed,
      ):

        @handle.on_update
        def _(_ev) -> None:
          self._shoot_requested = True

    self._gui_get_env_idx = get_env_idx

  def _gui_active(self) -> bool:
    return self._gui_enabled is not None and self._gui_enabled.value

  def _apply_gui_shot(
    self,
    env_ids: torch.Tensor,
    start: torch.Tensor,
    target_y: torch.Tensor,
    speed: torch.Tensor,
  ) -> None:
    """Overwrite start, target_y and speed (in place) for the env shown in the viewer."""
    if not self._gui_active():
      return
    assert self._gui_get_env_idx is not None
    assert self._gui_angle is not None
    assert self._gui_distance is not None
    assert self._gui_target is not None
    assert self._gui_speed is not None
    mask = env_ids == self._gui_get_env_idx()
    if not bool(mask.any()):
      return

    angle = math.radians(self._gui_angle.value)
    dist = self._gui_distance.value
    start[mask, 0] = self.cfg.goal_x + dist * math.sin(angle)
    start[mask, 1] = dist * math.cos(angle)
    target_y[mask] = self._gui_target.value
    speed[mask] = self._gui_speed.value

  # Arrow for ball in simulation
  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    env_indices = visualizer.get_env_indices(self.num_envs)
    if not env_indices:
      return
    import numpy as np

    pos = self.ball.data.root_link_pos_w[:, :2].cpu().numpy()
    vel = self.ball.data.root_link_lin_vel_w[:, :2].cpu().numpy()
    for i in env_indices:
      start = np.array([pos[i, 0], pos[i, 1], BALL_RADIUS])
      end = start + 0.3 * np.array([vel[i, 0], vel[i, 1], 0.0])
      visualizer.add_arrow(start, end, color=(1.0, 0.4, 0.0, 0.9), width=0.02)


@dataclass(kw_only=True)
class ShotCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  ball_entity_name: str = "ball"
  ball_radius: float = BALL_RADIUS

  goal_x: float = -0.2
  distance_range: tuple[float, float] = (2.0, 4.0)
  angle_range: tuple[float, float] = (30.0, 150.0)
  target_y_range: tuple[float, float] = (-1.1, 1.1)
  speed_range: tuple[float, float] = (1.0, 5.0)

  resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

  def build(self, env: ManagerBasedRlEnv) -> ShotCommand:
    return ShotCommand(self, env)


##
# Observation.
##
def shot_ball_state(env: ManagerBasedRlEnv, command_name: str = "shot") -> torch.Tensor:
  term = env.command_manager.get_term(command_name)
  return term.ball_state_b
