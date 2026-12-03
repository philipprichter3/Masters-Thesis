"""CartPole: a minimal example of a jaxppo environment.

A pole is attached by an un-actuated joint to a cart moving along a frictionless
track. The agent pushes the cart left or right; the goal is to keep the pole
upright for as long as possible.

Dynamics and constants follow the classic control problem of Barto, Sutton and
Anderson (1983), as in the standard `CartPole-v1` benchmark:

- observation: `[x, x_dot, theta, theta_dot]` (cart position/velocity, pole
  angle/angular velocity), float32 of shape (4,).
- actions: `0` push left, `1` push right.
- reward: `+1` for every step (including the terminating one).
- termination: `|theta| > 12 degrees` or `|x| > 2.4`.
- truncation: not handled here; use `envs.training.wrap(env, episode_length=500)`.

The environment is written for a *single* instance: `reset` and `step` are pure
functions of JAX arrays, so the wrappers can `jit` and `vmap` them.
"""

import chex
import jax
import jax.numpy as jnp

from jaxppo.envs import spaces
from jaxppo.envs.base import Action, Env, EnvState, Info, Observation, State


class CartPole(Env):
    """Classic cart-pole balancing task with discrete actions."""

    def __init__(
        self,
        gravity: float = 9.8,
        masscart: float = 1.0,
        masspole: float = 0.1,
        length: float = 0.5,  # half the pole's length
        force_mag: float = 10.0,
        tau: float = 0.02,  # seconds between state updates
        theta_threshold_radians: float = 12 * 2 * jnp.pi / 360,
        x_threshold: float = 2.4,
    ):
        self.gravity = gravity
        self.masscart = masscart
        self.masspole = masspole
        self.total_mass = masspole + masscart
        self.length = length
        self.polemass_length = masspole * length
        self.force_mag = force_mag
        self.tau = tau
        self.theta_threshold_radians = theta_threshold_radians
        self.x_threshold = x_threshold

    def reset(self, key: chex.PRNGKey) -> State:
        """Starts from a random state close to the upright equilibrium."""
        x, x_dot, theta, theta_dot = jax.random.uniform(
            key, shape=(4,), minval=-0.05, maxval=0.05
        )
        env_state = {"x": x, "x_dot": x_dot, "theta": theta, "theta_dot": theta_dot}
        return State(
            env_state=env_state,
            observation=self._get_obs(env_state),
            reward=jnp.float32(0.0),
            done=jnp.bool_(False),
        )

    def step(self, key: chex.PRNGKey, state: State, action: Action) -> State:
        """Integrates the equations of motion for one time step (Euler)."""
        del key  # the dynamics are deterministic
        s = state.env_state
        force = jnp.where(action == 1, self.force_mag, -self.force_mag)

        costheta = jnp.cos(s["theta"])
        sintheta = jnp.sin(s["theta"])
        temp = (
            force + self.polemass_length * s["theta_dot"] ** 2 * sintheta
        ) / self.total_mass
        thetaacc = (self.gravity * sintheta - costheta * temp) / (
            self.length
            * (4.0 / 3.0 - self.masspole * costheta**2 / self.total_mass)
        )
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass

        env_state = {
            "x": s["x"] + self.tau * s["x_dot"],
            "x_dot": s["x_dot"] + self.tau * xacc,
            "theta": s["theta"] + self.tau * s["theta_dot"],
            "theta_dot": s["theta_dot"] + self.tau * thetaacc,
        }
        done = (jnp.abs(env_state["x"]) > self.x_threshold) | (
            jnp.abs(env_state["theta"]) > self.theta_threshold_radians
        )
        return state.replace(
            env_state=env_state,
            observation=self._get_obs(env_state),
            reward=jnp.float32(1.0),
            done=done,
        )

    def _get_obs(self, state: EnvState) -> Observation:
        return jnp.stack(
            [state["x"], state["x_dot"], state["theta"], state["theta_dot"]]
        ).astype(jnp.float32)

    def _get_info(self, state: EnvState) -> Info:
        return {}

    @property
    def num_actions(self) -> int:
        return 2

    @property
    def action_space(self) -> spaces.Discrete:
        return spaces.Discrete(self.num_actions)

    @property
    def observation_shape(self) -> tuple:
        return (4,)

    @property
    def observation_space(self) -> spaces.Box:
        high = jnp.array(
            [
                2 * self.x_threshold,
                jnp.finfo(jnp.float32).max,
                2 * self.theta_threshold_radians,
                jnp.finfo(jnp.float32).max,
            ]
        )
        return spaces.Box(-high, high, self.observation_shape, jnp.float32)

    @property
    def state_space(self) -> spaces.Dict:
        return spaces.Dict(
            {
                "x": spaces.Box(-jnp.inf, jnp.inf, ()),
                "x_dot": spaces.Box(-jnp.inf, jnp.inf, ()),
                "theta": spaces.Box(-jnp.inf, jnp.inf, ()),
                "theta_dot": spaces.Box(-jnp.inf, jnp.inf, ()),
            }
        )
