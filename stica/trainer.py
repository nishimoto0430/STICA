import multiprocessing
import os
import time
import numpy as np
import torch
import torchvision
from PIL import ImageDraw
import wandb
from agent import Agent, Dreamer
from replay_buffer import ReplayBuffer
import utils_lib as utils
import torch.distributed as dist
from env import SAFETY_GYM_ENVS, Env, EnvBatcher, SafetyGymEnv, EnvBatcher_OCRL
import inspect 
import gym
import torch.nn.functional as F
import matplotlib.cm as cm

class Trainer:

    def __init__(self, config):
        if config['buffer_prefill'] <= 0:
            raise ValueError()
        if config['pretrain_obs_p'] + config['pretrain_dyn_p'] > 1:
            raise ValueError()
        self.config = config
        self.env, categorical, seed_type = self._create_env_from_config(config)
        self.replay_buffer = ReplayBuffer(config, self.env, categorical, seed_type)
        if categorical:
            num_actions = self.env.action_space.n
            self.agent = Agent(config, num_actions, categorical).to(config['model_device'])
        else:
            num_actions = self.env.action_space.shape[0]
            self.agent = Agent(config, num_actions, categorical).to(config['model_device'])
        except_keys = ['buffer/size', 'buffer/total_reward', 'buffer/num_episodes']
        self.summarizer = utils.MetricsSummarizer(except_keys=except_keys)
        self.last_eval = 0
        self.total_eval_time = 0

    def close(self):
        self.env.close()

    @staticmethod
    def _create_env_from_config(config, eval=False, num_envs=0):
        if config['task'] in SAFETY_GYM_ENVS:
            categorical = False
            seed_type = 0
            action_repeat = 2
            max_episode_length = 1000
        elif config['task'] == 'TargetEnv' or config['task'] == 'PushEnv':
            categorical = True
            seed_type = 1
            action_repeat = 1
            max_episode_length = 100
        else:
            categorical = False
            seed_type = 1
            action_repeat = 1
            max_episode_length = 100
        env = Env(config['task'], False, config['seed'], max_episode_length, action_repeat)
        if eval:
            if config['task'] in SAFETY_GYM_ENVS:
                env_name = SafetyGymEnv
                categorical = False
                env=EnvBatcher(
                env_name,
                (config['task'], False, config['seed'], max_episode_length, action_repeat),
                {},
                num_envs)
            elif config['task'] == 'TargetEnv' or config['task'] == 'PushEnv':
                env=EnvBatcher_OCRL(config['task'], False, config['seed'], max_episode_length, action_repeat, num_envs)
                categorical = True
            else:
                env=EnvBatcher_OCRL(config['task'], False, config['seed'], max_episode_length, action_repeat, num_envs)
                categorical = False
        return env, categorical, seed_type

    def _create_buffer_obs_policy(self):
        # actor-critic policy acting on buffer data at index
        config = self.config
        agent = self.agent
        device = next(agent.parameters()).device
        wm = agent.wm
        ac = agent.ac
        replay_buffer = self.replay_buffer
        dreamer = None

        @torch.no_grad()
        def policy(index):
            nonlocal dreamer
            if dreamer is None:
                prefix = config['wm_memory_length'] - 1
                start_o = replay_buffer.get_obs([[index]], device=device, prefix=prefix + 1)
                start_a = replay_buffer.get_actions([[index - 1]], device=device, prefix=prefix)
                start_r = replay_buffer.get_rewards([[index - 1]], device=device, prefix=prefix)
                start_done = replay_buffer.get_done([[index - 1]], device=device, prefix=prefix)

                dreamer = Dreamer(config, wm, mode='observe', ac=ac, store_data=False)
                dreamer.observe_reset(start_o, start_a, start_r, start_done)
                a = dreamer.act()
            else:
                o = replay_buffer.get_obs([[index]], device=device)
                a = replay_buffer.get_actions([[index - 1]], device=device)
                r = replay_buffer.get_rewards([[index - 1]], device=device)
                done = replay_buffer.get_done([[index - 1]], device=device)
                dreamer.observe_step(a, o, r, done)
                a = dreamer.act()
            return a.squeeze().tolist()
        return policy

    def _create_start_z_sampler(self, temperature):
        obs_model = self.agent.wm.obs_model
        replay_buffer = self.replay_buffer

        @torch.no_grad()
        def sampler(n):
            idx = utils.random_choice(replay_buffer.size, n, device=replay_buffer.device)
            o, _, _, done, _ = replay_buffer.get_data(idx, prefix=0)
            done = done.unsqueeze(1)
            z = obs_model.eval().encode_sample(o, temperature=temperature)
            z = z.squeeze(1)
            z = z[:, 1:, :]
            return z

        return sampler

    def run(self):
        config = self.config
        replay_buffer = self.replay_buffer
        log_every = 20
        self.last_eval = 0
        self.total_eval_time = 0

        # prefill the buffer with randomly collected data
        print("Prefilling the buffer with random data...")
        random_policy = lambda index: replay_buffer.sample_random_action()
        for _ in range(config['buffer_prefill'] - 1):
            replay_buffer.step(random_policy,True)
            metrics = {}
            utils.update_metrics(metrics, replay_buffer.metrics(), prefix='buffer/')
            self.summarizer.append(metrics)
            if replay_buffer.size % log_every == 0:
                wandb.log(self.summarizer.summarize())

        # final prefill step
        replay_buffer.step(random_policy,True)
        metrics = {}
        utils.update_metrics(metrics, replay_buffer.metrics(), prefix='buffer/')

        # pretrain on the prefilled data
        print("Training on prefilled data...")
        self._pretrain()
        eval_metrics = self._evaluate()
        metrics.update(eval_metrics)
        self.summarizer.append(metrics)
        wandb.log(self.summarizer.summarize())
        budget = config['budget'] - config['pretrain_budget']
        budget_per_step = 0
        budget_per_step += config['wm_train_steps'] * config['wm_batch_size'] * config['wm_sequence_length']
        budget_per_step += config['ac_batch_size'] * config['ac_horizon']
        num_batches = budget / budget_per_step
        train_every = (replay_buffer.capacity - config['buffer_prefill']) / num_batches

        step_counter = 0
        while replay_buffer.size < replay_buffer.capacity:
            # collect data in real environment
            print("Collecting data in real environment...")
            collect_policy = self._create_buffer_obs_policy()
            should_log = False
            while step_counter <= train_every and replay_buffer.size < replay_buffer.capacity:
                if replay_buffer.size - self.last_eval >= config['eval_every']:
                    metrics = self._evaluate()
                    utils.update_metrics(metrics, replay_buffer.metrics(), prefix='buffer/')
                    self.summarizer.append(metrics)
                    wandb.log(self.summarizer.summarize())
                replay_buffer.step(collect_policy)
                step_counter += 1

                if replay_buffer.size % log_every == 0:
                    should_log = True

            # train world model and actor-critic
            print("Training world model and actor-critic...")
            metrics_hist = []
            while step_counter >= train_every:
                step_counter -= train_every
                metrics = self._train_step()
                metrics_hist.append(metrics)

            metrics = utils.mean_metrics(metrics_hist)
            utils.update_metrics(metrics, replay_buffer.metrics(), prefix='buffer/')

            # evaluation
            print("Evaluation")
            if replay_buffer.size - self.last_eval >= config['eval_every'] and \
                    replay_buffer.size < replay_buffer.capacity:
                eval_metrics = self._evaluate()
                metrics.update(eval_metrics)
                should_log = True

            self.summarizer.append(metrics)
            if should_log:
                wandb.log(self.summarizer.summarize())

        # final evaluation
        metrics = self._evaluate()
        utils.update_metrics(metrics, replay_buffer.metrics(), prefix='buffer/')
        self.summarizer.append(metrics)
        wandb.log(self.summarizer.summarize())

        # save final model
        if config['save']:
            filename = 'agent_final.pt'
            checkpoint = {'config': dict(config), 'state_dict': self.agent.state_dict()}
            torch.save(checkpoint, os.path.join(wandb.run.dir, filename))
            wandb.save(filename)

    def _pretrain(self):
        config = self.config
        agent = self.agent
        device = next(agent.parameters()).device
        wm = agent.wm
        obs_model = wm.obs_model
        ac = agent.ac
        replay_buffer = self.replay_buffer

        # pretrain slot-based autoencoder
        wm_total_batch_size = config['wm_batch_size'] * config['wm_sequence_length']
        budget = config['pretrain_budget'] * config['pretrain_obs_p']
        while budget > 0:
            indices = torch.randperm(replay_buffer.size, device=replay_buffer.device)
            while len(indices) > 0 and budget > 0:
                idx = indices[:wm_total_batch_size]
                indices = indices[wm_total_batch_size:]
                o = replay_buffer.get_obs(idx, device=device)
                _ = wm.optimize_pretrain_ae(o)
                budget -= idx.numel()
        # encode all observations once, since the encoder does not change anymore
        indices = torch.arange(replay_buffer.size, dtype=torch.long, device=replay_buffer.device)
        o = replay_buffer.get_obs(indices.unsqueeze(0), prefix=1, device=device, return_next=True)  # 1 for context
        with torch.no_grad():
            z_dist,_ = obs_model.eval().encode(o)
        # pretrain transformer-base dynamics model
        budget = config['pretrain_budget'] * config['pretrain_dyn_p']
        while budget > 0:
            for idx in replay_buffer.generate_uniform_indices(
                    config['wm_batch_size'], config['wm_sequence_length'], extra=2):  # 2 for context + next
                z, logits = obs_model.sample_z(z_dist, idx=idx.flatten(), return_logits=True)
                z, logits = [x.squeeze(1).unflatten(0, idx.shape) for x in (z, logits)]
                z = z[:, :-1]
                target_latent_z = logits[:, 2:]
                idx = idx[:, :-2]
                _, a, r, done, _ = replay_buffer.get_data(idx, device=device, prefix=1)
                _ = wm.optimize_pretrain_dyn(z, a, r, done, target_latent_z)
                budget -= idx.numel()
                if budget <= 0:
                    break
        # pretrain ac
        budget = config['pretrain_budget'] * (1 - config['pretrain_obs_p'] + config['pretrain_dyn_p'])
        while budget > 0:
            for idx in replay_buffer.generate_uniform_indices(
                    config['ac_batch_size'], config['ac_horizon'], extra=2):  # 2 for context + next
                z = obs_model.sample_z(z_dist, idx=idx.flatten())
                z = z.squeeze(1).unflatten(0, idx.shape)
                idx = idx[:, :-2]
                _, a, r, done, _ = replay_buffer.get_data(idx, device=device, prefix=1)
                d = done
                h = None
                g = wm.to_discounts(d)
                z, r, g, d = [x[:, 1:] for x in (z, r, g, d)]
                _ = ac.optimize_pretrain(z, h, r, g, d)
                budget -= idx.numel()
                if budget <= 0:
                    break
        ac.sync_target()

    def _train_step(self):
        config = self.config
        agent = self.agent
        device = next(agent.parameters()).device
        wm = agent.wm
        ac = agent.ac
        replay_buffer = self.replay_buffer

        # train wm
        for _ in range(config['wm_train_steps']):
            metrics_i = {}
            idx = replay_buffer.sample_indices(config['wm_batch_size'], config['wm_sequence_length'])
            o, a, r, done, _ = \
                replay_buffer.get_data(idx, device=device, prefix=1, return_next_obs=True)  # 1 for context

            z, h, met = wm.optimize(o, a, r, done)
            utils.update_metrics(metrics_i, met, prefix='wm/')

            o, a, r, done = [x[:, :-1] for x in (o, a, r, done)]

        metrics = metrics_i  # only use last metrics

        # train actor-critic
        create_start = lambda x, size: utils.windows(x, size).flatten(0, 1)
        start_z = create_start(z, 2)
        start_a = create_start(a, 1)
        start_r = create_start(r, 1)
        start_done = create_start(done, 1)
        idx = utils.random_choice(start_z.shape[0], config['ac_batch_size'], device=start_z.device)
        start_z, start_a, start_r, start_done = \
            [x[idx] for x in (start_z, start_a, start_r, start_done)]

        dreamer = Dreamer(config, wm, mode='imagine', ac=ac, store_data=True,
                          start_z_sampler=self._create_start_z_sampler(temperature=1))
        dreamer.imagine_reset(start_z, start_a, start_r, start_done)
        for _ in range(config['ac_horizon']):
            a = dreamer.act()
            dreamer.imagine_step(a)
        z, o, h, a, r, g, d, weights = dreamer.get_data()
        if config['wm_discount_threshold'] == 0:
            d = None  # save some computation, since all dones are False in this case
        ac_metrics = ac.optimize(z, h, a, r, g, d, weights)
        utils.update_metrics(metrics, ac_metrics, prefix='ac/')

        return metrics

    @torch.no_grad()
    def _evaluate(self):
        start_time = time.time()
        config = self.config
        agent = self.agent
        device = next(agent.parameters()).device
        wm = agent.wm
        ac = agent.ac
        replay_buffer = self.replay_buffer

        metrics = {}
        metrics['buffer/visits'] = replay_buffer.visit_histogram()
        metrics['buffer/sample_probs'] = replay_buffer.sample_probs_histogram()
        recon_img, imagine_slot, slot_recon_img, recon_img_a_red, recon_img_v_red = self._create_eval_images()
        metrics['eval/recons'] = wandb.Image(recon_img)
        metrics['eval/recons_a'] = wandb.Image(recon_img_a_red)
        metrics['eval/recons_v'] = wandb.Image(recon_img_v_red)
        metrics['eval/slot_recons'] = wandb.Image(slot_recon_img)
        metrics['eval/imagine_slot'] = wandb.Image(imagine_slot)

        num_episodes = config['eval_episodes']
        num_envs = max(min(num_episodes, int(multiprocessing.cpu_count() * config['cpu_p'])), 1)

        eval_env, _, _ = Trainer._create_env_from_config(config, eval=True, num_envs=num_envs)
        start_obs=eval_env.reset()
        start_obs = utils.preprocess_obs(start_obs, device).unsqueeze(1)
        dreamer = Dreamer(config, wm, mode='observe', ac=ac, store_data=False)
        dreamer.observe_reset_single(start_obs)

        scores = []
        current_scores = np.zeros(num_envs)
        finished = np.zeros(num_envs, dtype=bool)
        num_truncated = 0
        while len(scores) < num_episodes:
            a = dreamer.act()
            o, r, done, cost = eval_env.step(a.squeeze(1).cpu().numpy())
            not_finished = ~finished
            current_scores[not_finished] += r[not_finished]

            for i in range(num_envs):
                if not finished[i]:
                    if done[i]:
                        finished[i] = True
            o = utils.preprocess_obs(o, device).unsqueeze(1)
            r = torch.as_tensor(r, dtype=torch.float, device=device).unsqueeze(1)
            done = torch.as_tensor(done, device=device).unsqueeze(1)
            z, h, _, d, _ = dreamer.observe_step(a, o, r, done)

            if np.all(finished):
                # only reset if all environments are finished to remove bias for shorter episodes
                scores.extend(current_scores.tolist())
                num_scores = len(scores)
                if num_scores >= num_episodes:
                    if num_scores > num_episodes:
                        scores = scores[:num_episodes]  # unbiased, just pick first
                    break
                current_scores[:] = 0
                finished[:] = False
                start_o=eval_env.reset()
                start_o = utils.preprocess_obs(start_o, device).unsqueeze(1)
                dreamer = Dreamer(config, wm, mode='observe', ac=ac, store_data=False)
                dreamer.observe_reset_single(start_o)
        eval_env.close()
        if num_truncated > 0:
            print(f'{num_truncated} episode(s) truncated')

        score_metrics = {
            'score_mean': np.mean(scores),
            'score_std': np.std(scores),
            'score_median': np.median(scores),
            'score_min': np.min(scores),
            'score_max': np.max(scores),
        }
        metrics.update({f'eval/{key}': value for key, value in score_metrics.items()})
        end_time = time.time()
        eval_time = end_time - start_time

        self.total_eval_time += eval_time
        metrics['eval/total_time'] = self.total_eval_time

        self.last_eval = replay_buffer.size
        return metrics

    @torch.no_grad()
    def _create_eval_images(self):
        config = self.config
        agent = self.agent
        replay_buffer = self.replay_buffer
        obs_model = agent.wm.obs_model.eval()
        dyn_model = agent.wm.dyn_model.eval()
        actor_model = agent.ac.actor_model.eval()
        critic_model = agent.ac.critic_model.eval()
            
        # recon_img, slot_recon_img, recon_img_a_red, recon_img_v_red
        idx = utils.random_choice(replay_buffer.size, 10, device=replay_buffer.device).unsqueeze(1)        
        o, _, _, done, _ = replay_buffer.get_data(idx, prefix=0)
        z = obs_model.encode_sample(o, temperature=0)

        _, vis_attn_a = actor_model(z.flatten(0,1)[:,1:], visual=True)
        _, vis_attn_v = critic_model(z.flatten(0,1)[:,1:], visual=True)
        vis_attn_a = vis_attn_a.mean(1)[:, 0]
        vis_attn_v = vis_attn_v.mean(1)[:, 0]
        vis_attn_a[:,0] = 0
        vis_attn_v[:,0] = 0
        recons, _, masks, slot_recons, _, _  = obs_model.slotae.decode(z)
        cmap_red = cm.get_cmap('Reds')
        color_a_red = cmap_red(vis_attn_a.cpu())
        color_v_red = cmap_red(vis_attn_v.cpu())
        color_a_red = torch.tensor(color_a_red)[:,:,:3].unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, 64, 64)
        color_v_red = torch.tensor(color_v_red)[:,:,:3].unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, 64, 64)
        recon_a_red = torch.sum(color_a_red.to('cuda') * masks, dim=1)  # [B, 3, H, W]
        recon_v_red = torch.sum(color_v_red.to('cuda') * masks, dim=1)  # [B, 3, H, W]

        recon_img = [o.unsqueeze(-4), recons.unsqueeze(-4)]
        recon_img_a_red = [o.unsqueeze(-4), recon_a_red.unsqueeze(-4).unsqueeze(-4)]
        recon_img_v_red = [o.unsqueeze(-4), recon_v_red.unsqueeze(-4).unsqueeze(-4)]

        slot_recon_img = [slot_recons[:,:,0,:,:,:].unsqueeze(-4), slot_recons[:,:,1,:,:,:].unsqueeze(-4), 
        slot_recons[:,:,2,:,:,:].unsqueeze(-4),slot_recons[:,:,3,:,:,:].unsqueeze(-4),slot_recons[:,:,4,:,:,:].unsqueeze(-4),slot_recons[:,:,5,:,:,:].unsqueeze(-4)]
        recon_img = torch.cat(recon_img, dim=0).squeeze(1).transpose(0, 1).flatten(0, 1)
        recon_img = torchvision.utils.make_grid(recon_img, nrow=o.shape[0], padding=2)
        recon_img = utils.to_image(recon_img)
        
        recon_img_a_red = torch.cat(recon_img_a_red, dim=0).squeeze(1).transpose(0, 1).flatten(0, 1)
        recon_img_a_red = torchvision.utils.make_grid(recon_img_a_red, nrow=o.shape[0], padding=2)
        recon_img_a_red = utils.to_image(recon_img_a_red)
        recon_img_v_red = torch.cat(recon_img_v_red, dim=0).squeeze(1).transpose(0, 1).flatten(0, 1)
        recon_img_v_red = torchvision.utils.make_grid(recon_img_v_red, nrow=o.shape[0], padding=2)
        recon_img_v_red = utils.to_image(recon_img_v_red)

        slot_recon_img = torch.cat(slot_recon_img, dim=0).squeeze(1).transpose(0, 1).flatten(0, 1)
        slot_recon_img = torchvision.utils.make_grid(slot_recon_img, nrow=o.shape[0], padding=2)
        slot_recon_img = utils.to_image(slot_recon_img)

        # imagine_img
        idx = idx[:5]
        start_o = replay_buffer.get_obs(idx, prefix=1)  # 1 for context
        start_a = replay_buffer.get_actions(idx, prefix=1)[:, :-1]
        start_r = replay_buffer.get_rewards(idx, prefix=1)[:, :-1]
        start_done = replay_buffer.get_done(idx, prefix=1)[:, :-1]
        start_z = obs_model.encode_sample(start_o, temperature=0)
        start_z = start_z[:, :, 1:, :]
        horizon = config['wm_sequence_length']
        dreamer = Dreamer(config, agent.wm, mode='imagine', ac=agent.ac, store_data=True,
                          start_z_sampler=self._create_start_z_sampler(temperature=0), always_compute_obs=False)
        dreamer.imagine_reset(start_z, start_a, start_r, start_done, keep_start_data=True)
        for _ in range(horizon):
            a = dreamer.act()
            dreamer.imagine_step(a, temperature=1)
        z, o, _, a, r, g, d, weights = dreamer.get_data()
        z = z[0, :-1].unsqueeze(0)
        o, slot1, _, slot2, _,_  = obs_model.slotae.decode(z)
        a, r, g, weights = [x.cpu().numpy() for x in (a, r, g, weights)]
        imagine_slot = torch.cat([o.unsqueeze(2),slot2],dim=2)
        imagine_slot = imagine_slot.transpose(0, 2)

        imagine_slot = imagine_slot.unsqueeze(1)
        imagine_slot = imagine_slot.transpose(2, 3).flatten(0, 3)
        pad = 2
        extra_pad = 38
        imagine_slot = utils.make_grid(imagine_slot, nrow=slot2.shape[1], padding=(pad + extra_pad, pad))
        imagine_slot = utils.to_image(imagine_slot[:, extra_pad:])

        return recon_img, imagine_slot, slot_recon_img, recon_img_a_red, recon_img_v_red
