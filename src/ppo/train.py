"""Host-side quantum rollouts; supplied jaxppo GAE and PPO loss on device."""
import functools

import jax
import jax.numpy as jnp
import numpy as np
import optax
from tqdm.auto import tqdm

from jaxppo.training.ppo.losses import compute_ppo_loss
from jaxppo.training.types import Transition
from logs.training_logger import TrainingLogger
from ppo.ppo import PPO
from rl_utils.schedules import objective_weights


def train(env, hyper_params, seed=0, steps=5000):

    agent = PPO(
        env.observation_space, 
        env.action_space, 
        hyper_params.get('HIDDEN_SIZES', (512, 256)), 
        seed
    )

    logger = TrainingLogger(hyper_params)

    unroll = int(hyper_params.get('UNROLL_LENGTH', 32))

    chunks = int(hyper_params.get('NUM_MINIBATCHES', 4))

    batch = int(hyper_params.get('BATCH_SIZE', 8))  # sequences per minibatch

    epochs = int(hyper_params.get('NUM_UPDATES_PER_BATCH', 4))

    if min(unroll, chunks, batch, epochs, steps) <= 0:

        raise ValueError('Positive rollout and training sizes required')
    
    optimizer = optax.chain(
        optax.clip_by_global_norm(hyper_params.get('MAX_GRAD_NORM', .5)), 
        optax.adam(hyper_params.get('LR', 3e-4))
    )

    state = optimizer.init(agent.params)

    loss = functools.partial(
        compute_ppo_loss, 
        ppo_network=agent.networks,
        discounting=hyper_params.get('GAMMA', .993), 
        gae_lambda=hyper_params.get('GAE_LAMBDA', .95),
        clipping_epsilon=hyper_params.get('CLIPPING_EPSILON', .2),
        entropy_cost=hyper_params.get('ENTROPY_COST', .001),
        vf_coefficient=hyper_params.get('VF_LOSS_COEFFICIENT', .5)
    )

    @jax.jit
    def update(params, state, data, key):

        (_, metrics), grads = jax.value_and_grad(
            loss, 
            has_aux=True
        )(params, data, key)

        updates, state = optimizer.update(
            grads, 
            state, 
            params
        )

        return optax.apply_updates(params, updates), state, metrics

    obs, _ = env.reset(seed=seed)

    rng = np.random.default_rng(seed)

    t = 0

    with tqdm(total=steps, desc='PPO Training', unit='step') as progress:

        while t < steps:

            length = min(unroll, steps-t)

            count = min(batch*chunks, (steps-t)//length)

            rows = []

            for _ in range(count):

                seq = []

                for _ in range(length):

                    action, extra = agent.sample(obs)

                    next_obs, _, done, truncated, info = env.step(np.asarray(action, dtype=np.float32))

                    if truncated:
                        raise NotImplementedError('Current quantum wrapper never truncates; time-limit bootstrapping needs adaptation')
                    
                    weights = objective_weights(
                        t+1, 
                        hyper_params.get('C_START', [0.,1.]), 
                        hyper_params.get('C_END',[0.,1.]), 
                        hyper_params.get('C_WIDTH',20000), 
                        hyper_params.get('C_MEAN',40000)
                    )

                    reward = float(np.dot(weights, info['objectives']))

                    seq.append(Transition(
                        obs, 
                        action, 
                        reward, 
                        float(not done), 
                        next_obs,
                        {
                            'state_extras': {'truncation': 0.}, 
                            'policy_extras': extra
                        })
                    )
                    
                    t += 1

                    logger.record_for_snapshot(info)

                    obs = next_obs

                    if done:

                        logger.finalize_snapshot(t)
                        obs, _ = env.reset()

                    if not (len(seq) == length and len(rows) == count - 1):

                        logger.update(t)

                    progress.update(1)

                rows.append(
                    jax.tree_util.tree_map(
                        lambda *xs: jnp.stack(xs), 
                        *seq
                    ))

            data = jax.tree_util.tree_map(
                lambda *xs: jnp.stack(xs), 
                *rows
            )

            metrics_list = []

            for _ in range(epochs):

                order = rng.permutation(count)

                for start in range(0, count, batch):

                    mini = jax.tree_util.tree_map(
                        lambda x: x[order[start:start+batch]], 
                        data
                    )

                    agent.key, key = jax.random.split(agent.key)

                    agent.params, state, metrics = update(
                        agent.params, 
                        state, 
                        mini, key
                    )

                    metrics_list.append(jax.device_get(metrics))

            metrics = {k: float(np.mean([m[k] for m in metrics_list])) for k in metrics_list[0]}

            metrics['reward'] = float(jnp.mean(data.reward))

            logger.record_step(metrics)
            logger.update(t)
            
    return agent, logger
