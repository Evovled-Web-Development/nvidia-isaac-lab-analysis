# Inside NVIDIA Isaac Lab 3.1

**Evolved Web Development · Independent source review · 28 December 2026**

How can a simulator return a penalty for a cart that went off the track and, in the very same call, show the policy a cart near the centre? In Isaac Lab the reward and observation can describe different episodes. That detail matters when you build a replay buffer, debug a policy or compare two training runs.

This walkthrough follows one batch through [Isaac Lab v3.1.0](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.1.0). It covers the robot learning layer of NVIDIA Isaac, with Cartpole as a small enough example to audit end to end. The accompanying Python example checks the arithmetic and illustrates the reset boundary on a CPU. It contains no NVIDIA code and runs without a simulator.

## Where the learning happens

The runner owns the policy and optimiser. The environment turns actions into transitions. The physics backend advances the mechanism. A renderer can supply camera observations, but the state-based Cartpole task reads joint data directly. A policy can therefore learn to balance the pole without seeing a single pixel.

```mermaid
flowchart TD
    A["Policy selects a batch of actions"] --> B["Action manager scales joint efforts"]
    B --> C["Physics advances the scene"]
    C --> D["Termination and reward managers score the transition"]
    D --> E{"Which rows ended?"}
    E -->|Ended| F["Optionally capture final observations and reset those rows"]
    E -->|Continuing| G["Keep current state"]
    F --> H["Build the next observation batch"]
    G --> H
    H --> A
    D --> I["Runner records rewards and end flags"]
```

### Start with the task ID

The [Gymnasium registrations](https://github.com/isaac-sim/IsaacLab/blob/v3.1.0/source/isaaclab_tasks/isaaclab_tasks/core/cartpole/__init__.py) resolve two similar names to different implementations.

| Task | Where to look first | What to change there |
| --- | --- | --- |
| `Isaac-Cartpole` | [Manager configuration](https://github.com/isaac-sim/IsaacLab/blob/v3.1.0/source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_manager_env_cfg.py#L60-L181) | Joint selection, observation terms, rewards, events and stop conditions |
| `Isaac-Cartpole-Direct` | [CartpoleEnv](https://github.com/isaac-sim/IsaacLab/blob/v3.1.0/source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_direct_env.py#L38-L85) | Explicit tensor operations in task methods |

For the manager version, searching the task folder for a complete training loop leads nowhere. The configuration supplies terms to the shared [ManagerBasedRLEnv.step](https://github.com/isaac-sim/IsaacLab/blob/v3.1.0/source/isaaclab/isaaclab/envs/manager_based_rl_env.py#L209-L274). In the direct version, read `_get_observations` to see the concatenation order of relative cart position, pole angle, cart velocity and pole angular velocity. A model expecting those four columns will still accept four columns in the wrong order. Test with a state in which each component is distinct.

## Follow one action

1. **Process the batch.** The default scene has 4,096 environments. Each policy row supplies one action for the sliding joint. With the configured scale of 100, an input of 0.25 requests an effort of 25 before any downstream limits. The pole moves indirectly through the motion of its base.
2. **Advance time.** Each physics interval lasts 1/120 second. Decimation of two gives one decision per 1/60 second of simulated time. The five-second horizon therefore spans 300 decisions or 600 physics intervals. These numbers say nothing about wall-clock throughput.
3. **Check who owns the loop.** When the backend handles decimation, one simulation call covers both intervals. Otherwise Python loops twice. Action application has its own ownership check. A profiler counting calls to `sim.step` alone can undercount the simulated time. Watch the step counter and the interval passed to `scene.update`.
4. **Score the outcome.** The environment increments episode counters and computes terminations before rewards. The reward terms can now use the outcome of the current action. The configured cart limits are −3 and +3. There is no separate pole-angle cutoff in this manager configuration. A badly tilted pole can incur a penalty while the episode continues.
5. **Reset selected rows.** Ordinary task resets affect the rows marked done. An external reset request can also truncate ongoing rows. The environment then updates commands, applies any interval events and builds the observations returned to the runner.

### Why a reward of one becomes 0.0167

The [Cartpole weights](https://github.com/isaac-sim/IsaacLab/blob/v3.1.0/source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_manager_env_cfg.py#L117-L151) define a rate. [RewardManager.compute](https://github.com/isaac-sim/IsaacLab/blob/v3.1.0/source/isaaclab/isaaclab/managers/reward_manager.py) multiplies the sum of weighted terms by the decision interval. For an ongoing step, with pole angle in radians, the rate is

```text
1 − angle² − 0.01 × |cart velocity| − 0.005 × |pole angular velocity|
```

At rest and upright the step earns 1/60. At an angle of 0.2 with speeds of 0.5 and 1.0 the rate is 0.95 and the step earns about 0.01583. The termination term has weight −2 and goes through the same time scaling. The zero-weight success metric contributes nothing to the sum.

Changing decimation from two to four halves the decision frequency. A constant reward rate still integrates to the same return over a fixed simulated second. A one-step penalty doubles in magnitude, and the controller has fewer chances to recover. If comparing policies across these settings, record the action frequency and discount horizon alongside the returns.

### Which observation belongs in replay?

Suppose row A crosses the cart limit while row B stays upright. The call returns A's failure flag and penalty alongside A's new starting observation. B continues uninterrupted. When enabled, `compute_final_obs` places a pre-reset observation batch in `extras["final_obs"]` on reset steps. Select the relevant rows using the end flags. The field is cleared at the beginning of the next step.

For a true terminal state the usual value target stops at the reward. For a time limit on a continuing task, a learner may bootstrap from the final state. Substituting the next episode's initial observation estimates the value of a fresh start. Check whether your RL wrapper already performs this correction before adding it yourself.

## What changes in 3.1?

The [3.0 release](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0) separated task definitions from several physics and rendering choices. The 3.1 release adds experimental compiled task execution and new sensor paths, including Newton OptiX cameras. It also deprecates the Isaac Sim / Kit execution path within Isaac Lab. That deprecation concerns how Lab launches simulation. It does not describe the lifecycle of the separate Isaac Sim product.

A useful performance experiment starts with state observations and a fixed batch size. Time policy inference, simulation and reward/observation processing separately after warm-up. Repeat with cameras, keeping their resolution and update rate in the results. Synchronise GPU work at timing boundaries. If task processing consumes 20% of a step, even eliminating that cost entirely caps the overall speedup at 1.25×. A faster task kernel alone cannot predict training throughput.

## Run the companion example

From this repository with Python 3.10 or later, run

```sh
python trace_step.py
python -m unittest -v
```

The example takes supplied post-physics states and prints the rate-integrated reward, end flags and cart positions before and after a hypothetical reset. It uses a deterministic reset to zero for clarity. It does not integrate equations of motion, implement the full manager API or train a network.

To inspect the actual task on a compatible machine, follow the [upstream prerequisites and release instructions](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.1.0). In a separate directory use

```sh
git clone --depth 1 --branch v3.1.0 https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole --viz newton physics=newton_mjwarp
```

For a first debugging pass, inspect a single row at the termination computation, immediately before reset and again at return. Record the row index, episode counter and end flags together. A sudden position jump paired with a reset is expected. The same jump in a continuing row deserves investigation.

## From a cart to a quadruped

A legged robot adds a practical constraint. Its controller must reconstruct the training observation at the correct instant. Start with a recorded, stationary joint state. Compare the ordered, normalised input vector from the deployment software against the training pipeline, then compare the resulting targets with actuators disabled. Check whether each output represents effort, position or an offset from a nominal pose. The Cartpole effort scale has no general meaning for a legged robot.

This analysis is based on static source inspection. The companion tests cover the educational model only. No GPU benchmarks, simulator training runs or hardware trials are claimed. NVIDIA and the Isaac Lab project have no affiliation with this independent review.
