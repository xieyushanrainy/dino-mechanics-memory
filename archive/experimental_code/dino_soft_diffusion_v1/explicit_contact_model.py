from __future__ import annotations
# Archived standalone experiment; E15d is the supported mixed diffusion path.

import torch
from torch import nn
from torch.nn import functional as F

from experiments.diffusion_rigid_trace_v1.core import ResidualBlock, timestep_embedding


def tangent_frame(normal):
    z = torch.zeros_like(normal); z[..., 2] = 1
    x = torch.zeros_like(normal); x[..., 0] = 1
    axis = torch.where((normal[..., 2].abs() < 0.9)[..., None], z, x)
    first = F.normalize(torch.linalg.cross(normal, axis, dim=-1), dim=-1, eps=1e-8)
    second = F.normalize(torch.linalg.cross(normal, first, dim=-1), dim=-1, eps=1e-8)
    return first, second


def contact_basis(reference, weight, active, normal, spread, point_valid):
    """Return zero-centred normal/tangent basis fields for sampled coefficients."""
    anchor = torch.einsum("btn,bni->bti", weight, reference.float())
    distance = torch.linalg.vector_norm(reference[:, None].float() - anchor[:, :, None], dim=-1)
    sigma = spread.clamp(0.08, 1.0)[..., None]
    profile = torch.exp(-0.5 * (distance / sigma).square()) * active[..., None]
    tangent_1, tangent_2 = tangent_frame(normal)
    directions = torch.stack((normal, tangent_1, tangent_2), dim=-2).contiguous()
    basis = (profile[..., None, None] * directions[:, :, None]).contiguous()
    mask = point_valid[:, None, :, None, None].to(basis.dtype)
    basis = basis * mask
    centre = basis.sum(2, keepdim=True) / mask.sum(2, keepdim=True).clamp_min(1)
    return (basis - centre) * mask, distance, profile


def factor_contact_deformation(deformation, reference, weight, active, normal, point_valid):
    """Least-squares contact coefficients plus the unexplained residual field."""
    mask = point_valid[:, None].to(deformation.dtype)
    anchor = torch.einsum("btn,bni->bti", weight, reference.float())
    distance = torch.linalg.vector_norm(reference[:, None].float() - anchor[:, :, None], dim=-1)
    energy = deformation.square().sum(-1) * mask
    spread = torch.sqrt((energy * distance.square()).sum(-1) / energy.sum(-1).clamp_min(1e-8))
    spread = torch.where(active > 0, spread.clamp(0.08, 1.0), spread.new_full(spread.shape, 0.35))
    basis, _, _ = contact_basis(reference, weight, active, normal, spread, point_valid)
    coefficient = (deformation[..., None, :] * basis).sum((2, 4))
    coefficient = coefficient / basis.square().sum((2, 4)).clamp_min(1e-8)
    explicit = torch.einsum("btk,btnki->btni", coefficient, basis)
    residual = (deformation - explicit) * mask[..., None]
    return torch.cat((coefficient, spread[..., None]), -1), residual, explicit


def decode_contact_coefficients(coefficient, reference, weight, active, normal, point_valid):
    basis, _, _ = contact_basis(
        reference, weight, active, normal, coefficient[..., 3], point_valid,
    )
    return torch.einsum("btk,btnki->btni", coefficient[..., :3], basis)


class ExplicitContactAutoencoder(nn.Module):
    """Residual trajectory AE with explicit normal/tangent/spread variables."""

    def __init__(self, latent_dim=16, width=64, dino_width=24):
        super().__init__(); self.latent_dim=latent_dim; self.width=width
        self.point_dino=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,64),nn.SiLU(),nn.Linear(64,dino_width))
        self.encoder_in=nn.Conv1d(3+3+dino_width,width,3,padding=1)
        self.encoder_blocks=nn.ModuleList(ResidualBlock(width,width) for _ in range(3)); self.encoder_context=nn.Parameter(torch.zeros(1,width)); self.encoder_out=nn.Conv1d(width*2,latent_dim,3,padding=1)
        self.decoder_in=nn.Conv1d(latent_dim+6+4+3+dino_width,width,3,padding=1)
        self.decoder_blocks=nn.ModuleList(ResidualBlock(width,width) for _ in range(4)); self.decoder_context=nn.Sequential(nn.Linear(latent_dim+4,width),nn.SiLU(),nn.Linear(width,width))
        self.decoder_out=nn.Sequential(nn.GroupNorm(8,width),nn.SiLU(),nn.Conv1d(width,3,3,padding=1))

    def _static(self,reference,dino,frames):
        value=torch.cat((reference.float(),self.point_dino(dino.float())),-1)
        return value[:,None].expand(-1,frames,-1,-1).contiguous()

    def encode(self,residual,reference,dino,point_valid):
        residual=residual.contiguous(); b,t,n,_=residual.shape; feature=torch.cat((residual,self._static(reference,dino,t)),-1).contiguous()
        x=self.encoder_in(feature.permute(0,2,3,1).contiguous().reshape(b*n,-1,t)); context=self.encoder_context.expand(b*n,-1).contiguous()
        for block in self.encoder_blocks: x=block(x,context)
        x=x.reshape(b,n,self.width,t); mask=point_valid[:,:,None,None]
        mean=(x*mask).sum(1)/mask.sum(1).clamp_min(1); maximum=x.masked_fill(~mask,-torch.inf).amax(1); maximum=torch.where(torch.isfinite(maximum),maximum,torch.zeros_like(maximum))
        return self.encoder_out(torch.cat((mean,maximum),1)).transpose(1,2)

    def decode_residual(self,latent,coefficient,path,reference,dino,point_valid):
        b,t,_=latent.shape; n=reference.shape[1]; dynamic=torch.cat((latent,path,coefficient),-1)[:,:,None].expand(-1,-1,n,-1).contiguous()
        feature=torch.cat((dynamic,self._static(reference,dino,t)),-1); x=self.decoder_in(feature.permute(0,2,3,1).reshape(b*n,-1,t))
        context=self.decoder_context(torch.cat((latent,coefficient),-1).mean(1))[:,None].expand(-1,n,-1).reshape(b*n,-1)
        for block in self.decoder_blocks: x=block(x,context)
        prediction=self.decoder_out(x).reshape(b,n,3,t).permute(0,3,1,2); mask=point_valid[:,None,:,None].to(prediction.dtype); prediction=prediction*mask
        return (prediction-prediction.sum(2,keepdim=True)/mask.sum(2,keepdim=True).clamp_min(1))*mask


class ExplicitStateDenoiser(nn.Module):
    """Jointly denoise explicit contact coefficients and propagation latent."""

    def __init__(self,state_dim,condition_dim,frames,width=128,blocks=5):
        super().__init__(); self.width=width; self.frame=nn.Parameter(torch.randn(1,width,frames)*0.02)
        self.input=nn.Conv1d(state_dim+6+7,width,3,padding=1); self.condition=nn.Sequential(nn.Linear(condition_dim+width,width),nn.SiLU(),nn.Linear(width,width))
        self.blocks=nn.ModuleList(ResidualBlock(width,width) for _ in range(blocks)); self.output=nn.Sequential(nn.GroupNorm(8,width),nn.SiLU(),nn.Conv1d(width,state_dim,3,padding=1))

    def forward(self,noisy_state,path,contact,step,condition):
        context=self.condition(torch.cat((condition,timestep_embedding(step,self.width).to(noisy_state.dtype)),-1)); x=self.input(torch.cat((noisy_state,path,contact),-1).transpose(1,2))+self.frame
        for block in self.blocks: x=block(x,context)
        return self.output(x).transpose(1,2)
