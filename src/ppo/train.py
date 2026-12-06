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
        hyper_params['HIDDEN_SIZES'], 
        seed
    )

    logger = TrainingLogger(hyper_params)

    unroll = hyper_params['UNROLL_LENGTH']
    chunks = hyper_params['NUM_MINIBATCHES']
    batch = hyper_params['BATCH_SIZE']
    epochs = hyper_params['NUM_UPDATES_PER_BATCH']

    optimizer = optax.chain(
        optax.clip_by_global_norm(hyper_params['MAX_GRAD_NORM']), 
        optax.adam(hyper_params['LR'])
    )

    state = optimizer.init(agent.params)

    loss = functools.partial(
        compute_ppo_loss, 
        ppo_network=agent.networks,
        discounting=hyper_params['GAMMA'], 
        gae_lambda=hyper_params['GAE_LAMBDA'],
        clipping_epsilon=hyper_params['CLIPPING_EPSILON'],
        entropy_cost=hyper_params['ENTROPY_COST'],
        vf_coefficient=hyper_params['VF_LOSS_COEFFICIENT']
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

            #iterations in each batch

            length = min(unroll, steps-t)

            #num of minibatches * batch count = length
            #->for i in count for j in length step env, record data
            #when this is done use data to train PPO

            count = min(batch*chunks, (steps-t)//length)

            rows = []

            for _ in range(count):

                seq = []

                for _ in range(length):

                    #sample the action from the agent

                    action, extra = agent.sample(obs)

                    #progress the quantum simulation

                    next_obs, _, done, _, info = env.step(np.asarray(action, dtype=np.float32))

                    #compute weighted reward

                    weights = objective_weights(
                        t+1, 
                        hyper_params.get('C_START', [0.,1.]), 
                        hyper_params.get('C_END',[0.,1.]), 
                        hyper_params.get('C_WIDTH',20000), 
                        hyper_params.get('C_MEAN',40000)
                    )

                    reward = float(np.dot(weights, info['objectives']))

                    #create history needed for PPO optimization for current unroll length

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

                #add seq to rows

                rows.append(
                    jax.tree_util.tree_map(
                        lambda *xs: jnp.stack(xs), 
                        *seq
                    ))

            #create treemap of data (which consists of rows which consists of seq)

            data = jax.tree_util.tree_map(
                lambda *xs: jnp.stack(xs), 
                *rows
            )

            metrics_list = []

            #epochs = NUM_UPDATES_PER_BATCH -> update PPO epochs times using the batched data, afterwards clear batch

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
