

import time
import torch
from model.MSPDE.sigma_f import sigma_f
import torch.nn.functional as F

 

def sample_gaussian(shape):
    return torch.randn(*shape)

def sample_rademacher(shape):
    return (torch.rand(*shape).ge(0.5)).float() * 2 - 1

def sample_v(shape, vtype='rademacher'):
    if vtype == 'rademacher':
        return sample_rademacher(shape)
    elif vtype == 'normal' or vtype == 'gaussian':
        return sample_gaussian(shape)
    else:
        Exception(f'vtype {vtype} not supported')
def compute_velocity(  psi,dx,dy):
    """Compute geostrophic velocities (u,v) from streamfunction psi."""
    
    return -torch.diff(psi, dim=-1) /  dy, torch.diff(psi, dim=-2) /  dx
 


 

def sigma_f_driff ( outmodel,device,a1):
        arr_kwargs = {'dtype':torch.float64, 'device':  device}
        T = 0.04404017864245354
        dx=0.18330300000000221*1e-3
        dy=0.18330200000000474*1e-3
        dt=1*1e-7
        a0 =a1
        # print(a0)       # a0 =compute_a1(device)
        alpha =1#11/3
        beta =1
        J=5
         
        dx = torch.tensor(  dx, **arr_kwargs)
        dy = torch.tensor(  dy, **arr_kwargs)  
         
        stream_f =sigma_f( outmodel,  a0,  J, alpha,  beta, dx,  dy,   device)  
        stream_f=F.pad(stream_f , pad=(1,1,1,1), mode='circular' )
        # U,V = compute_velocity(stream_f , dx,  dy)
        U1,V1 = compute_velocity(stream_f , dx,  dy)
        U,V =U1/dx,V1/dy
        return  U,V 


def ga(outmodel,device,x,rand_adv,a1): 
        U,V=  sigma_f_driff(outmodel,device,a1)    
        x=F.pad(x , pad=(1,1,1,1), mode='circular' )  
        sigma_dot_grad_q=  - rand_adv( x, U ,V ) 
        # print("sigma_dot_grad_q shape", U.shape, V.shape, sigma_dot_grad_q.shape)
         
      
        return sigma_dot_grad_q


def ssm(outmodel,x ,device,rand_adv, a1 ,training=True):
    
    v = sample_v(x.shape, vtype='rademacher').to(x)
     
    loss1= (outmodel ** 2).view(x.size(0), -1).sum(1, keepdim=False) / 2  

    mu_to_div=    ga(outmodel,device,x,rand_adv,a1)
    loss2 = (
             torch.autograd.grad(mu_to_div, x, v, create_graph=training)[0] * v
        ).view(x.size(0), -1).sum(1, keepdim=False)
  
    loss =loss2 +  loss1 
    return loss 

 