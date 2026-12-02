from typing import Callable
import flax.linen as nn
import jax.numpy as jnp

from jaxrl5.networks import default_init


class AdaZero(nn.Module):
    act: Callable
    
    @nn.compact
    def __call__(self, x, cond):
        cond = self.act(cond)
        gamma = nn.Dense(x.shape[-1], kernel_init=nn.initializers.zeros)(cond)
        beta = nn.Dense(x.shape[-1], kernel_init=nn.initializers.zeros)(cond)
        return x * (1 + gamma) + beta

class StateFraction(nn.Module):
    fraction_preprocess_cls: nn.Module
    cond_encoder_cls: nn.Module
    base_cls: nn.Module
    
    @nn.compact
    def __call__(self, observations: jnp.ndarray, fractions: jnp.ndarray) -> jnp.ndarray:
        fractions = fractions.reshape(observations.shape[0], 1)  # (B, 1) shape check, make sure that time has the same dimension as s and a
        f_ff = self.fraction_preprocess_cls()(fractions)
        f_cond = self.cond_encoder_cls()(f_ff)
        inputs = jnp.concatenate([observations, f_cond], axis=-1)
        outputs = self.base_cls()(inputs)
        outputs = AdaZero(act=nn.silu)(outputs, f_cond)

        value = nn.Dense(1, kernel_init=default_init(), name="OutputVDense")(outputs)

        return jnp.squeeze(value, -1)

class StateActionFraction(nn.Module):
    fraction_preprocess_cls: nn.Module
    cond_encoder_cls: nn.Module
    base_cls: nn.Module
    
    @nn.compact
    def __call__(self, observations: jnp.ndarray, actions: jnp.ndarray, fractions: jnp.ndarray) -> jnp.ndarray:
        fractions = fractions.reshape(observations.shape[0], 1)  # (B, 1) shape check, make sure that time has the same dimension as s and a
        f_ff = self.fraction_preprocess_cls()(fractions)
        f_cond = self.cond_encoder_cls()(f_ff)
        inputs = jnp.concatenate([observations, actions, f_cond], axis=-1)
        outputs = self.base_cls()(inputs)
        outputs = AdaZero(act=nn.silu)(outputs, f_cond)

        value = nn.Dense(1, kernel_init=default_init(), name="OutputVDense")(outputs)

        return jnp.squeeze(value, -1)
