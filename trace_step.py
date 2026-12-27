"""Illustrate ordinary Cartpole transitions from supplied post-physics states."""
from dataclasses import dataclass


@dataclass(frozen=True)
class State:
    x: float = 0
    angle: float = 0
    speed: float = 0
    omega: float = 0


@dataclass(frozen=True)
class Transition:
    reward: float
    terminated: bool
    truncated: bool
    before_reset: State
    next_obs: State


def step(state: State, decision: int, decimation: int = 2) -> Transition:
    """One row, one-based decision count, fixed 120 Hz physics, no external reset."""
    if decision < 1 or decimation < 1:
        raise ValueError("decision and decimation must be positive")
    terminated = abs(state.x) > 3
    truncated = decision * decimation >= 600
    rate = (-2 if terminated else 1) - state.angle**2
    rate -= 0.01 * abs(state.speed) + 0.005 * abs(state.omega)
    # Zero is a teaching fixture in place of randomised reset events.
    obs = State() if terminated or truncated else state
    return Transition(rate * decimation / 120, terminated, truncated, state, obs)


if __name__ == "__main__":
    rows = [(State(3.1), 17), (State(1, .2, .5, 1), 17), (State(-1), 300)]
    print("row  reward    terminated  truncated  final_x  next_x")
    for i, (state, count) in enumerate(rows):
        t = step(state, count)
        print(f"{i:3} {t.reward:9.6f}  {str(t.terminated):10}  {str(t.truncated):9}"
              f"  {t.before_reset.x:7.2f}  {t.next_obs.x:6.2f}")
