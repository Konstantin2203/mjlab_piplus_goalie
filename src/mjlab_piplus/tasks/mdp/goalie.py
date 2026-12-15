"""Goalkeeper functions:
Observations (goal in relation to the robot), terminations, rewards and helper classes.

Coordinates as in shot.py: x points from the goal into the field, the goal line
lies at GOAL_X (relative to the origin of each environment), y is sideways.
"""

import torch

from mjlab_piplus.objects import BALL_RADIUS

__all__ = [
  "ball_missed",
  "ball_saved",
  "ball_proximity",
  "goal_conceded",
  "goal_pos_b",
  "goal_proximity",
  "end_after_event",
  "event_once",
  "kick_away",
  "ball_away",
  "saved_stance",
  "base_height",
  "reward_after_event",
  "return_to_start_position",
  "facing_away",
  "kick_direction",
  "height_below_min",
  "goalie_positioning",
]

# x position of the goal line. Must match the pos of goal line / posts
# and ShotCommandCfg.goal_x.
GOAL_X = -0.2

# Half of the inner goal width (1.8 m goal).
GOAL_HALF_WIDTH = 0.9

# Half of the goal line width (5 cm line).
LINE_HALF_WIDTH = 0.025


class end_after_event:
  """Ends the episode delay_s seconds after the condition was true for the first time."""

  def __init__(self, cfg, env):
    # Step at which the event happened, -1 = not happened yet.
    self.event_step = torch.full(
      (env.num_envs,), -1, dtype=torch.long, device=env.device
    )

  def __call__(self, env, condition, delay_s=1.0):
    step = env.episode_length_buf
    self.event_step[step <= 1] = -1  # new episode: reset
    first = condition(env) & (self.event_step < 0)
    self.event_step[first] = step[first]  # remember when the event happened
    delay_steps = int(round(delay_s / env.step_dt))
    return (self.event_step >= 0) & (step - self.event_step >= delay_steps)


class event_once:
  """Returns 1 when the condition becomes true for the first time in this episode, else 0."""

  def __init__(self, cfg, env):
    self.fired = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

  def __call__(self, env, condition):
    self.fired[env.episode_length_buf <= 1] = False  # new episode: reset
    now = condition(env) & ~self.fired
    self.fired |= now
    return now.float()


class reward_after_event:
  """Gives reward_fn only from delay_s seconds after condition was first true in this episode."""

  def __init__(self, cfg, env):
    self.event_step = torch.full(
      (env.num_envs,), -1, dtype=torch.long, device=env.device
    )

  def reset(self, env_ids=None):
    if env_ids is None:
      env_ids = slice(None)
    self.event_step[env_ids] = -1

  def __call__(self, env, condition, reward_fn, delay_s=0.0, **reward_params):
    step = env.episode_length_buf
    self.event_step[step <= 1] = -1
    first = condition(env) & (self.event_step < 0)
    self.event_step[first] = step[first]
    delay_steps = int(round(delay_s / env.step_dt))
    active = (self.event_step >= 0) & (step - self.event_step >= delay_steps)
    return active.float() * reward_fn(env, **reward_params)


##
# Observation.
##


def goal_pos_b(env, goal_pos=(GOAL_X, 0.0)):
  """Goal center relative to the robot: [in front of me, left of me]."""
  robot = env.scene["robot"]
  goal = torch.tensor(goal_pos, device=env.device) + env.scene.env_origins[:, :2]

  # Rotate into the base frame (like kick.py)
  base_xy = robot.data.root_link_pos_w[:, :2]
  heading = robot.data.heading_w
  cos_h, sin_h = torch.cos(heading), torch.sin(heading)
  delta = goal - base_xy
  return torch.stack(
    [
      cos_h * delta[:, 0] + sin_h * delta[:, 1],
      -sin_h * delta[:, 0] + cos_h * delta[:, 1],
    ],
    dim=1,
  )


##
# Terminations.
##


def _ball_xy_local(env):
  """Ball position relative to the origin of its own environment."""
  ball = env.scene["ball"]
  return ball.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]

def _shot_active(env, command_name="shot"):
  """True once the ball was actually shot (not during pre-roll / waiting)."""
  return env.command_manager.get_term(command_name).shot_active


def goal_conceded(env, goal_x=GOAL_X, half_width=GOAL_HALF_WIDTH):
  """Goal: the whole ball is behind the goal line, between the posts."""
  xy = _ball_xy_local(env)
  behind_line = xy[:, 0] < goal_x - LINE_HALF_WIDTH - BALL_RADIUS
  between_posts = xy[:, 1].abs() < half_width
  return behind_line & between_posts


def ball_missed(env, goal_x=GOAL_X, half_width=GOAL_HALF_WIDTH):
  """Miss: the ball is past the goal line, but outside the posts."""
  xy = _ball_xy_local(env)
  behind_line = xy[:, 0] < goal_x - LINE_HALF_WIDTH - BALL_RADIUS
  outside_posts = xy[:, 1].abs() >= half_width
  return behind_line & outside_posts


def ball_saved(env, goal_x=GOAL_X, away_speed=0.1, stop_speed=0.1, near_dist=0.5):
  """Save: the ball is still in front of the goal and rolls away from it,
  or lies still close to the robot.
  """
  # TODO: A rebound off the post also counts as a save. Discuss in the team.

  ball = env.scene["ball"]
  robot = env.scene["robot"]
  xy = _ball_xy_local(env)
  vel = ball.data.root_link_lin_vel_w[:, :2]
  speed = torch.norm(vel, dim=1)

  in_front = xy[:, 0] > goal_x
  moving_away = vel[:, 0] > away_speed

  dist_to_robot = torch.norm(
    ball.data.root_link_pos_w[:, :2] - robot.data.root_link_pos_w[:, :2], dim=1
  )
  stopped_near = (speed < stop_speed) & (dist_to_robot < near_dist)

  return in_front & (moving_away | stopped_near) & _shot_active(env)


##
# Rewards.
##


def ball_proximity(env, near_dist=1.0, std=0.3):
  """Reward for being close to the ball (only within near_dist), between 0 and 1."""
  ball = env.scene["ball"]
  robot = env.scene["robot"]
  d = torch.norm(
    ball.data.root_link_pos_w[:, :2] - robot.data.root_link_pos_w[:, :2], dim=1
  )
  reward = torch.where(d < near_dist, torch.exp(-((d / std) ** 2)), torch.zeros_like(d))
  return reward #* _shot_active(env).float()


def goal_proximity(env, goal_x=GOAL_X, max_forward=1, max_side=0.9):
  """Penalty (use a negative weight!) when the goalkeeper moves too far in front of or beside the goal.
  Returns how far he is outside the allowed area.
  """
  robot = env.scene["robot"]
  xy = robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
  dist = xy[:, 0] - goal_x
  too_far = (dist - max_forward).clamp(min=0.0)
  too_wide = (xy[:, 1].abs() - max_side).clamp(min=0.0)
  return too_far + too_wide


def kick_away(env, near_dist=3.0, target_x=8.8, target_y=0, std=2.0):
  """Reward when the ball rolls away from our goal to a specific point in the opponent's half"""

  xy = _ball_xy_local(env)
  target = torch.tensor([target_x, target_y], device=env.device, dtype=xy.dtype)
  d = torch.norm(xy - target, dim=1)
  return torch.where(d < near_dist, torch.exp(-((d / std) ** 2)), torch.zeros_like(d))


def kick_direction(env, target_x=8.8, target_y=0.0, goal_x=GOAL_X):
  """Reward when the ball rolls towards the target point.
  1 = exactly towards the target, 0 = sideways or away. Only while the ball is in front of the goal.
  """
  ball = env.scene["ball"]
  xy = _ball_xy_local(env)
  vel = ball.data.root_link_lin_vel_w[:, :2]
  target = torch.tensor([target_x, target_y], device=env.device, dtype=xy.dtype)

  to_target = target - xy
  to_target = to_target / torch.norm(to_target, dim=1, keepdim=True)
  speed = torch.norm(vel, dim=1)
  vel_dir = vel / speed.clamp(min=1e-6).unsqueeze(1)

  cos_angle = (vel_dir * to_target).sum(dim=1)
  moving = speed > 0.1
  in_front = xy[:, 0] > goal_x
  return cos_angle.clamp(min=0.0) ** 4 * moving.float() * in_front.float()


def ball_away(env, goal_x=GOAL_X, away_speed=0.1):
  """Reward when ball rolls away from own goal"""
  ball = env.scene["ball"]
  xy = _ball_xy_local(env)
  vel = ball.data.root_link_lin_vel_w[:, :2]
  return ((xy[:, 0] > goal_x) & (vel[:, 0] > away_speed)).float()


def saved_stance(
  env,
  asset_cfg,
  target_height=0.33,
  height_std=0.1,
  target_feet_dist=0.163,
  feet_std=0.1,
):
  """Rewards when feet are close together and base height is close to the upright target"""
  robot = env.scene[asset_cfg.name]
  height = robot.data.root_link_pos_w[:, 2]
  r_height = torch.exp(-(((height - target_height) / height_std) ** 2))

  feet = robot.data.site_pos_w[:, asset_cfg.site_ids, :2]
  feet_dist = torch.norm(feet[:, 0] - feet[:, 1], dim=1)
  r_feet = torch.exp(-(((feet_dist - target_feet_dist) / feet_std) ** 2))

  return r_height * r_feet

def height_below_min(
    env,
    asset_cfg,
    min_height=0.25,
):
  """Penalty when the base drops below min_height"""
  robot = env.scene[asset_cfg.name]
  height = robot.data.root_link_pos_w[:, 2]
  
  return (min_height - height).clamp(min=0.0)

def return_to_start_position(env, position_x=0.0, position_y=0.0, std=0.3):
  """Reward when robot returns to start position"""
  robot = env.scene["robot"]
  xy = robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
  target = torch.tensor([position_x, position_y], device=env.device, dtype=xy.dtype)
  d = torch.norm(xy - target, dim=1)
  return torch.where(d < 0.5, torch.exp(-((d / std) ** 2)), torch.zeros_like(d))


def facing_away(env):
  """Punishing the robot when its not facing the opposition's goal"""
  heading = env.scene["robot"].data.heading_w
  return (-torch.cos(heading)).clamp(min=0.0)

def goalie_positioning(env, command_name="shot", std=0.2):
  """Reward for standing on the line between ball and goal center before the shot"""
  term = env.command_manager.get_term(command_name)
  origin = env.scene.env_origins[:, :2]
  robot = env.scene["robot"].data.root_link_pos_w[:, :2] - origin
  ball = _ball_xy_local(env)

  frac = (robot[:, 0] - GOAL_X) / (ball[:, 0] - GOAL_X).clamp(min=0.1)
  ideal_y = ball[:, 1] * frac
  r = torch.exp(-((robot[:, 1] - ideal_y) / std) ** 2)
  before_shot = (term.phase == 1) | (term.phase == 2)
  return r * before_shot.float()


##
# Metrics
##
def base_height(env):
  """Height of the base above the ground (for measuring only)."""
  return env.scene["robot"].data.root_link_pos_w[:, 2]
