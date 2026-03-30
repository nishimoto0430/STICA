import math
import torch
import torch.nn.functional as F
import torch.distributions as D
from torch import nn
from torch.distributions.utils import logits_to_probs
import nets
import utils_lib as utils
import numpy
from slot_autoencoder import SlotAutoEncoder
from itertools import permutations

class WorldModel(nn.Module):

    def __init__(self, config, num_actions, categorical=False):
        super().__init__()
        self.config = config
        self.num_actions = num_actions
        self.obs_model = ObservationModel(config)
        self.dyn_model = DynamicsModel(
            config, self.obs_model.z_dim, num_actions, categorical)

        self.obs_optimizer = utils.AdamOptim(
            self.obs_model.parameters(), lr=config['obs_lr'], eps=config['obs_eps'], weight_decay=config['obs_wd'],
            grad_clip=config['obs_grad_clip'])
        self.dyn_optimizer = utils.AdamOptim(
            self.dyn_model.parameters(), lr=config['dyn_lr'], eps=config['dyn_eps'], weight_decay=config['dyn_wd'],
            grad_clip=config['dyn_grad_clip'])

    @property
    def z_dim(self):
        return self.obs_model.z_dim

    @property
    def h_dim(self):
        return self.dyn_model.h_dim

    def optimize_pretrain_ae(self, o):
        obs_model = self.obs_model
        obs_model.train()
        z_dist,_ = obs_model.encode(o)
        z = obs_model.sample_z(z_dist, reparameterized=True)
        recons, post_recons, post_masks, _, mask_loss, mask_loss2 = \
                obs_model.slotae.decode(z)
        # no consistency loss required for pretraining
        dec_loss, dec_met = obs_model.compute_decoder_loss(recons, o)
        ent_loss, ent_met = obs_model.compute_entropy_loss(z_dist)
        obs_loss = dec_loss + ent_loss

        self.obs_optimizer.step(obs_loss)

        metrics = utils.combine_metrics([ent_met, dec_met])
        metrics['obs_loss'] = obs_loss.detach()
        return metrics

    def optimize_pretrain_dyn(self, z, a, r, done, target_logits):
        assert utils.same_batch_shape([z, a, r, done])
        assert utils.same_batch_shape_time_offset(z, target_logits, 1)
        dyn_model = self.dyn_model
        dyn_model.train()
        d = done
        g = self.to_discounts(done)
        target_weights = (~d[:, 1:]).float()
        tgt_length = target_logits.shape[1]
        z = z[:,:,1:,:]
        target_logits = target_logits[:,:,1:,:,:]
        preds, h, mems = dyn_model.predict(
            z, a, r[:, :-1], g[:, :-1], d[:, :-1], tgt_length, compute_consistency=True)
        dyn_loss, metrics = dyn_model.compute_dynamics_loss(
            preds, h, target_logits=target_logits, target_r=r[:, 1:], target_g=g[:, 1:], target_weights=target_weights)
        self.dyn_optimizer.step(dyn_loss)
        return metrics

    def optimize(self, o, a, r, done):
        assert utils.same_batch_shape([a, r, done])
        assert utils.same_batch_shape_time_offset(o, r, 1)

        obs_model = self.obs_model
        dyn_model = self.dyn_model

        self.eval()
        with torch.no_grad():
            context_z_dist,_ = obs_model.encode(o[:, :1])
            context_z = obs_model.sample_z(context_z_dist)
            next_z_dist,_ = obs_model.encode(o[:, -1:])
            next_logits = next_z_dist.base_dist.logits

        self.train()

        # observation model
        o = o[:, 1:-1]
        z_dist,_ = obs_model.encode(o)
        z = obs_model.sample_z(z_dist, reparameterized=True)
        recons,_,_,_,mask_loss,mask_loss2 = obs_model.slotae.decode(z)

        dec_loss, dec_met = obs_model.compute_decoder_loss(recons, o)
        ent_loss, ent_met = obs_model.compute_entropy_loss(z_dist)

        # dynamics model
        z = z.detach()
        z = torch.cat([context_z, z], dim=1)
        z_logits = z_dist.base_dist.logits
        target_logits = torch.cat([z_logits[:, 1:].detach(), next_logits.detach()], dim=1)
        d = done
        g = self.to_discounts(done)
        target_weights = (~d[:, 1:]).float()
        tgt_length = target_logits.shape[1]
        z = z[:,:,1:,:]
        z_logits = z_logits[:,:,1:,:]
        target_logits = target_logits[:,:,1:,:]

        preds, h, mems = dyn_model.predict(z, a, r[:, :-1], g[:, :-1], d[:, :-1], tgt_length, compute_consistency=True)
        dyn_loss, dyn_met = dyn_model.compute_dynamics_loss(
            preds, h, target_logits=target_logits, target_r=r[:, 1:], target_g=g[:, 1:], target_weights=target_weights)
        self.dyn_optimizer.step(dyn_loss)

        con_loss, con_met = obs_model.compute_consistency_loss(z_logits, preds['z_logits_consis'])

        obs_loss = dec_loss + con_loss + ent_loss
        self.obs_optimizer.step(obs_loss)

        metrics = utils.combine_metrics([dec_met, ent_met, con_met, dyn_met])
        metrics['obs_loss'] = obs_loss.detach()

        return z, h, metrics

    @torch.no_grad()
    def to_discounts(self, mask):
        assert utils.check_no_grad(mask)
        discount_factor = self.config['env_discount_factor']
        g = torch.full(mask.shape, discount_factor, device=mask.device)
        g = g * (~mask).float()
        return g


class ObservationModel(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.z_dim = config['z_categoricals'] * config['z_categories']
        h = config['obs_channels']
        activation = config['obs_act']
        norm = config['obs_norm']
        dropout_p = config['obs_dropout']
        num_channels = 3
        # no norm here
        slot_dict = dict(
            num_slots=config['obj_num']+1,  # at most 5 objects per scene
            slot_size=128,
            slot_mlp_size=256,
            num_iterations=4,
        )
        self.slotae = SlotAutoEncoder(
            resolution=(64, 64),
            clip_len=6,  # train on video clips of 6 frames,
            # Slot Attention
            slot_dict=dict(
                num_slots=config['obj_num']+1,  # at most 5 objects per scene
                slot_size=128,
                slot_mlp_size=256,
                num_iterations=4,
            ),
            # CNN Encoder
            enc_dict=dict(
                enc_channels=(3, 64, 64, 64, 64),
                enc_ks=5,
                enc_out_channels=128,
                enc_norm='',
            ),

            # CNN Decoder
            dec_dict=dict(
                dec_channels=(128, 64, 64, 64, 64),
                dec_resolution=(16, 16),
                dec_ks=5,
                dec_norm='',
            ),
            mask_coef =config['mask_coef'], 
        )
        
    @staticmethod
    def create_z_dist(logits, temperature=1):
        assert temperature > 0
        return D.Independent(D.OneHotCategoricalStraightThrough(logits=logits / temperature), 1)


    def encode(self, o):
        assert utils.check_no_grad(o)
        config = self.config

        kernel_dist, z_logits, _ = self.slotae.encode(o)
        z_logits = z_logits.unflatten(-1,
                                      (config['z_categoricals'], config['z_categories']))
        z_dist = ObservationModel.create_z_dist(z_logits)
        return z_dist, kernel_dist

    def sample_z(self, z_dist, reparameterized=False, temperature=1, idx=None, return_logits=False):
        config = self.config
        logits = z_dist.base_dist.logits
        assert (not reparameterized) == utils.check_no_grad(logits)
        if temperature == 0:
            assert not reparameterized
            with torch.no_grad():
                if idx is not None:
                    logits = logits[idx]
                indices = torch.argmax(logits, dim=-1)
                z = F.one_hot(indices, num_classes=self.config['z_categories']).flatten(
                    -2, -1).float()
            if return_logits:
                return z, logits  # actually wrong logits for temperature = 0
            return z

        if temperature != 1 or idx is not None:
            if idx is not None:
                logits = logits.permute(1, 0, 2, 3, 4)
                logits = logits[idx]
            z_dist = ObservationModel.create_z_dist(logits, temperature)
            if return_logits:
                logits = z_dist.base_dist.logits  # return new normalized logits

        z = z_dist.rsample() if reparameterized else z_dist.sample()
        z = z.flatten(-2, -1)
        if return_logits:
            return z, logits
        return z

    def encode_sample(self, o, reparameterized=False, temperature=1, idx=None, return_logits=False):
        z_dist, _ = self.encode(o)
        return self.sample_z(z_dist, reparameterized, temperature, idx, return_logits)

    def compute_decoder_loss(self, recons, o):
        assert utils.check_no_grad(o)
        config = self.config
        metrics = {}
        recon_mean = recons.flatten(0, 1).permute(0, 2, 3, 1)
        coef = config['obs_decoder_coef']
        if coef != 0:
            o = o.flatten(0, 1).permute(0, 2, 3, 1)
            recon_dist = D.Independent(D.Normal(recon_mean, torch.ones_like(recon_mean)), 3)
            loss = -coef * recon_dist.log_prob(o).mean()
            metrics['dec_loss'] = loss.detach()
        else:
            loss = torch.zeros(1, device=recons.device, requires_grad=False)
        metrics['recon_mae'] = torch.abs(o - recon_mean.detach()).mean()
        return loss, metrics

    def compute_entropy_loss(self, z_dist):
        config = self.config
        metrics = {}
        entropy = z_dist.entropy().mean()
        max_entropy = config['z_categoricals'] * \
            math.log(config['z_categories'])
        normalized_entropy = entropy / max_entropy
        metrics['z_ent'] = entropy.detach()
        metrics['z_norm_ent'] = normalized_entropy.detach()

        coef = config['obs_entropy_coef']
        if coef != 0:
            if config['obs_entropy_threshold'] < 1:
                # hinge loss, inspired by https://openreview.net/pdf?id=HkCjNI5ex
                loss = coef * \
                    torch.relu(
                        config['obs_entropy_threshold'] - normalized_entropy)
            else:
                loss = -coef * normalized_entropy
            metrics['z_entropy_loss'] = loss.detach()
        else:
            loss = torch.zeros(
                1, device=z_dist.base_dist.logits.device, requires_grad=False)

        return loss, metrics

    def compute_consistency_loss(self, z_logits, z_logits_consis):
        assert utils.check_no_grad(z_hat_probs)
        config = self.config
        metrics = {}
        coef = config['obs_consistency_coef']
        B, T, N, _, _ = z_logits_consis.shape
        indices = numpy.array(list(permutations(range(N))))
        permuted_target_z_logits = z_logits[:, :, indices]
        z_logits_repeat = z_logits_consis.repeat(indices.shape[0], 1, 1, 1, 1,1).permute(1,2,0,3,4,5)
        batch_size = B // 2
        distances = []
        for i in range(2):
            z_logits_part = z_logits_consis[i * batch_size:(i + 1) * batch_size]
            permuted_target_z_logits_part = z_logits[i * batch_size:(i + 1) * batch_size, :, indices]
            z_logits_repeat_part = z_logits_part.repeat(indices.shape[0], 1, 1, 1, 1, 1).permute(1, 2, 0, 3, 4, 5)
            distance_part = (permuted_target_z_logits_part - z_logits_repeat_part).abs().sum(-1).sum(-1).sum(-1)
            distances.append(distance_part)
            torch.cuda.empty_cache()
        z_logits_part = z_logits_consis[(i+1) * batch_size:]
        permuted_target_z_logits_part = z_logits[(i+1) * batch_size:, :, indices]
        z_logits_repeat_part = z_logits_part.repeat(indices.shape[0], 1, 1, 1, 1, 1).permute(1, 2, 0, 3, 4, 5)
        distance_part = (permuted_target_z_logits_part - z_logits_repeat_part).abs().sum(-1).sum(-1).sum(-1)
        distances.append(distance_part)
        torch.cuda.empty_cache()
        distance = torch.cat(distances, dim=0)
        permuted_target_z_logits = permuted_target_z_logits.flatten(0,1)
        z_logits_repeat = z_logits_repeat.flatten(0,1)
        batch_indices = torch.arange(z_logits_repeat.size(0))
        permuted_target_z_logits = permuted_target_z_logits[batch_indices, distance.argmin(dim=2,keepdim=True).squeeze(-1).flatten(0,1)]
        permuted_target_z_logits = permuted_target_z_logits.unflatten(0,(B,T))
        z_hat_probs = ObservationModel.create_z_dist(z_logits_consis).base_dist.probs
        if coef > 0:
            cross_entropy = -((z_hat_probs.detach() * permuted_target_z_logits).sum(-1))
            cross_entropy = cross_entropy.sum(-1)  # independent
            loss = coef * cross_entropy.mean()
            metrics['enc_prior_ce'] = cross_entropy.detach().mean()
            metrics['enc_prior_loss'] = loss.detach()
        else:
            loss = torch.zeros(1, device=z_logits.device, requires_grad=False)
        return loss, metrics


class DynamicsModel(nn.Module):

    def __init__(self, config, z_dim, num_actions, categorical=False):
        super().__init__()
        self.config = config
        
        embeds = {
            'z': {'in_dim': z_dim, 'categorical': False},
            'a': {'in_dim': num_actions, 'categorical': categorical}
        }
        modality_order = [f'z_{j}' for j in range(1, config['obj_num'] + 1)] + ['a']
        num_current = config['obj_num'] + 1

        if config['dyn_input_rewards']:
            embeds['r'] = {'in_dim': 0, 'categorical': False}
            modality_order.append('r')

        if config['dyn_input_discounts']:
            embeds['g'] = {'in_dim': 0, 'categorical': False}
            modality_order.append('g')

        self.modality_order = modality_order

        out_heads = {
            'z': {'hidden_dims': config['dyn_z_dims'], 'out_dim': z_dim},
            'r': {'hidden_dims': config['dyn_reward_dims'], 'out_dim': 1, 'final_bias_init': 0.0},
            'g': {'hidden_dims': config['dyn_discount_dims'], 'out_dim': 1,
                  'final_bias_init': config['env_discount_factor']}
        }

        memory_length = config['wm_memory_length']
        max_length = 1 + config['wm_sequence_length']  # 1 for context
        self.prediction_net = nets.PredictionNet(
            modality_order, num_current, embeds, out_heads, embed_dim=config['dyn_embed_dim'],
            activation=config['dyn_act'], norm=config['dyn_norm'], dropout_p=config['dyn_dropout'],
            feedforward_dim=config['dyn_feedforward_dim'], head_dim=config['dyn_head_dim'],
            num_heads=config['dyn_num_heads'], num_layers=config['dyn_num_layers'],
            memory_length=memory_length, max_length=max_length, obj_num=config['obj_num'])
    def get_mlp(self):
        return self.prediction_net.get_mlp()
    def get_embeds(self):
        return self.prediction_net.embeds
    @property
    def h_dim(self):
        return self.prediction_net.embed_dim

    def predict(self, z, a, r, g, d, tgt_length, heads=None, mems=None, return_attention=False,
                compute_consistency=False, tau=None):
        assert utils.check_no_grad(z, a, r, g, d)
        assert mems is None or utils.check_no_grad(*mems)
        config = self.config
        if compute_consistency:
            tgt_length += 1  # add 1 timestep for context
        
        z_splits = {f'z_{j}': z[:, :, j - 1, :] for j in range(1, config['obj_num'] + 1)}
        inputs = {**z_splits, 'a': a, 'r': r, 'g': g}
        heads = tuple(heads) if heads is not None else tuple(z_splits.keys()) + ('r', 'g')
        outputs = self.prediction_net(
            inputs, tgt_length, stop_mask=d, heads=heads, mems=mems, return_attention=return_attention, tau=tau)
        out, h, mems, attention = outputs if return_attention else (
            outputs + (None,))
        preds = {}
        if 'z_1' in heads:  # latent states
            z_categoricals = config['z_categoricals']
            z_categories = config['z_categories']
            z_logits = torch.stack([out[f'z_{j}'] for j in range(1, config['obj_num'] + 1)], dim=2).unflatten(-1, (z_categoricals, z_categories))
            if compute_consistency:
                # used for consistency loss
                preds['z_logits_consis'] = z_logits[:, :-1].detach()
                z_logits = z_logits[:, 1:]  # remove context
            preds['z_logits'] = z_logits
            z_dist = ObservationModel.create_z_dist(z_logits)
            preds['z_dist'] = z_dist

        if 'r' in heads:  # rewards
            r_params = out['r']
            if compute_consistency:
                r_params = r_params[:, 1:]  # remove context
            r_mean = r_params.squeeze(-1)
            r_dist = D.Normal(r_mean, torch.ones_like(r_mean))

            r_pred = r_dist.mean
            preds['r_dist'] = r_dist  # used for dynamics loss
            preds['r'] = r_pred

        if 'g' in heads:  # discounts
            g_params = out['g']
            if compute_consistency:
                g_params = g_params[:, 1:]  # remove context
            g_mean = g_params.squeeze(-1)
            g_dist = D.Bernoulli(logits=g_mean)

            g_pred = torch.clip(g_dist.mean, 0, 1)
            preds['g_dist'] = g_dist  # used for dynamics loss
            preds['g'] = g_pred

        return (preds, h, mems, attention) if return_attention else (preds, h, mems)

    def compute_dynamics_loss(self, preds, h, target_logits, target_r, target_g, target_weights):
        assert utils.check_no_grad(
            target_logits, target_r, target_g, target_weights)
        config = self.config
        losses = []
        metrics = {}

        metrics['h_norm'] = h.norm(dim=-1, p=2).mean().detach()

        if 'z_logits' in preds:
            z_logits = preds['z_logits']
            B,T,N,_,_ = z_logits.shape
            indices = numpy.array(list(permutations(range(N))))
            permuted_target_logits = target_logits[:, :, indices]
            z_logits_repeat = z_logits.repeat(indices.shape[0], 1, 1, 1, 1, 1).permute(1,2,0,3,4,5)
            batch_size = B // 2
            distances = []
            for i in range(2):
                z_logits_part = z_logits[i * batch_size:(i + 1) * batch_size]
                permuted_target_z_logits_part = target_logits[i * batch_size:(i + 1) * batch_size, :, indices]
                z_logits_repeat_part = z_logits_part.repeat(indices.shape[0], 1, 1, 1, 1, 1).permute(1, 2, 0, 3, 4, 5)
                distance_part = (permuted_target_z_logits_part - z_logits_repeat_part).abs().sum(-1).sum(-1).sum(-1)
                distances.append(distance_part)
                torch.cuda.empty_cache()
            z_logits_part = z_logits[(i+1) * batch_size:]
            permuted_target_z_logits_part = target_logits[(i+1) * batch_size:, :, indices]
            z_logits_repeat_part = z_logits_part.repeat(indices.shape[0], 1, 1, 1, 1, 1).permute(1, 2, 0, 3, 4, 5)
            distance_part = (permuted_target_z_logits_part - z_logits_repeat_part).abs().sum(-1).sum(-1).sum(-1)
            distances.append(distance_part)
            torch.cuda.empty_cache()
            distance = torch.cat(distances, dim=0)
            permuted_target_logits = permuted_target_logits.flatten(0,1)
            z_logits_repeat = z_logits_repeat.flatten(0,1)
            batch_indices = torch.arange(z_logits_repeat.size(0))
            permuted_target_logits = permuted_target_logits[batch_indices, distance.argmin(dim=2,keepdim=True).squeeze(-1).flatten(0,1)]
            permuted_target_logits = permuted_target_logits.unflatten(0,(B,T))
            z_dist = ObservationModel.create_z_dist(z_logits)
            z_logits = z_dist.base_dist.logits  # use normalized logits
            target_probs = logits_to_probs(permuted_target_logits)
            cross_entropy = -((target_probs * z_logits).sum(-1))
            cross_entropy = cross_entropy.sum(-1)  # independent
            cross_entropy = cross_entropy.mean(-1)
            weighted_cross_entropy = target_weights * cross_entropy
            weighted_cross_entropy = weighted_cross_entropy.sum() / target_weights.sum()

            coef = config['dyn_z_coef']
            if coef != 0:
                transition_loss = coef * weighted_cross_entropy
                losses.append(transition_loss)

                metrics['z_pred_loss'] = transition_loss.detach()
                metrics['z_pred_ent'] = z_dist.entropy().detach().mean()
                metrics['z_pred_ce'] = weighted_cross_entropy.detach()

            # doesn't check for q == 0
            kl = (target_probs * (permuted_target_logits - z_logits.detach())).mean()
            kl = F.relu(kl.mean())
            metrics['z_kl'] = kl
        if 'r' in preds:
            r_dist = preds['r_dist']
            r_pred = preds['r']
            coef = config['dyn_reward_coef']
            if coef != 0:
                r_loss = -coef * r_dist.log_prob(target_r).mean()
                losses.append(r_loss)
                metrics['reward_loss'] = r_loss.detach()
                metrics['reward_mae'] = torch.abs(
                    target_r - r_pred.detach()).mean()
            metrics['reward'] = r_pred.mean().detach()

        if 'g' in preds:
            g_dist = preds['g_dist']
            g_pred = preds['g']
            coef = config['dyn_discount_coef']
            if coef != 0:
                g_dist._validate_args = False
                g_loss = -coef * g_dist.log_prob(target_g).mean()
                losses.append(g_loss)
                metrics['discount_loss'] = g_loss.detach()
                metrics['discount_mae'] = torch.abs(
                    target_g - g_pred.detach()).mean()
            metrics['discount'] = g_pred.detach().mean()

        if len(losses) == 0:
            loss = torch.zeros(1, device=z.device, requires_grad=False)
        else:
            loss = sum(losses)
            metrics['dyn_loss'] = loss.detach()
        return loss, metrics
