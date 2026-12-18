import time
from matplotlib import pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from Get_device import get_device
from create_mkdir_or_not import create_mkdir_or_not
from plot_spectrum import plot_spec
from sigmadbt_wlt_function import Wlt_psi, compute_nu, compute_velocity


def laplacian_h_boundaries(f, fc):
    return fc*(torch.cat([f[...,1,1:-1],f[...,-2,1:-1], f[...,1], f[...,-2]], dim=-1) -
               torch.cat([f[...,0,1:-1],f[...,-1,1:-1], f[...,0], f[...,-1]], dim=-1))


def laplacian_h_nobc(f):
    return (f[...,2:,1:-1] + f[...,:-2,1:-1] + f[...,1:-1,2:] + f[...,1:-1,:-2]
            - 4*f[...,1:-1,1:-1])


def laplacian_h(f, fc):
    delta_f = torch.zeros_like(f)
    delta_f[...,1:-1,1:-1] = laplacian_h_nobc(f)
    delta_f_bound = laplacian_h_boundaries(f, fc)
    nx, ny = f.shape[-2:]
    delta_f[...,0,1:-1] = delta_f_bound[...,:ny-2]
    delta_f[...,-1,1:-1] = delta_f_bound[...,ny-2:2*ny-4]
    delta_f[...,0] = delta_f_bound[...,2*ny-4:nx+2*ny-4]
    delta_f[...,-1] = delta_f_bound[...,nx+2*ny-4:2*nx+2*ny-4]
    return delta_f

def arakawa_adv(q, u, v): 
    fxp = (u[...,1:-1,1:] + u[...,2:,1:] + u[...,1:-1,:-1] + u[...,2:,:-1]) * \
          (q[...,1:-1,1:-1] + q[...,2:,1:-1]) + 0.5*( (u[...,1:-1,1:] + u[...,2:,1:])* \
          (q[...,1:-1,1:-1] + q[...,2:,2:]) + (u[...,1:-1,:-1] + u[...,2:,:-1])* \
          (q[...,1:-1,1:-1] + q[...,2:,:-2]) )
    fxm = (u[...,:-2,1:] + u[...,:-2,:-1] + u[...,1:-1,:-1] + u[...,1:-1,1:]) * \
          (q[...,1:-1,1:-1] + q[...,:-2,1:-1]) + 0.5*( (u[...,1:-1,1:] + u[...,:-2,1:])* \
          (q[...,1:-1,1:-1] + q[...,:-2,2:]) + (u[...,:-2,:-1] + u[...,1:-1,:-1])* \
          (q[...,1:-1,1:-1] + q[...,:-2,:-2]) )
    fyp = (v[...,:-1,2:] + v[...,:-1,1:-1] + v[...,1:,1:-1] + v[...,1:,2:]) * \
          (q[...,1:-1,1:-1] + q[...,1:-1,2:]) + 0.5*( (v[...,1:,1:-1] + v[...,1:,2:])* \
          (q[...,1:-1,1:-1] + q[...,2:,2:]) + (v[...,:-1,2:] + v[...,:-1,1:-1])* \
          (q[...,1:-1,1:-1] + q[...,:-2,2:]) )
    fym = (v[...,:-1,1:-1] + v[...,:-1,:-2] + v[...,1:,:-2] + v[...,1:,1:-1]) * \
          (q[...,1:-1,1:-1] + q[...,1:-1,:-2]) + 0.5*( (v[...,1:,1:-1] + v[...,1:,:-2])* \
          (q[...,1:-1,1:-1] + q[...,2:,:-2]) + (v[...,:-1,1:-1] + v[...,:-1,:-2])* \
          (q[...,1:-1,1:-1] + q[...,:-2,:-2]) )
    return -(fxp - fxm + fyp - fym)/12

class MSPDE:
    def __init__(self, data_file, add_diss, folder):
        self.device = get_device(gpu_index=1)

        arr_kwargs = {'dtype':torch.float64, 'device': self.device}
        
        self.data_file = data_file
        
        self.T = 0.04404017864245354
        self.dx=0.18330300000000221*1e-3
        self.dy=0.18330200000000474*1e-3
        self.dt=1*1e-7
        self.a0 = 5e-2
        
        self.T = torch.tensor( self.T, **arr_kwargs)
        self.dx = torch.tensor( self.dx, **arr_kwargs)
        self.dy = torch.tensor( self.dy, **arr_kwargs)
        self.dt = torch.tensor( self.dt, **arr_kwargs)
        self.a0 = torch.tensor( self.a0, **arr_kwargs)
        self.dT=torch.tensor(1.0, **arr_kwargs) 
        self.a1=torch.tensor(1., **arr_kwargs)

        self.J=8
        self.alpha =11/3
        self.beta =1
        self.L= 4096
        self.N_rec=8
        
        self.a_norm = self._init_a_norm()
        
        self.folder_U, self.folder_V, self.folder_spec_UV = self._generate_folder(add_diss, folder)

    def _init_a_norm(self):
        _, u_noise, v_noise, _, _= self._Wlt_stream_func(self.dT) 
        u_nois,v_nois=u_noise.squeeze(0).squeeze(0),v_noise.squeeze(0).squeeze(0) 
        u_noise_s=torch.cat((u_nois,u_nois[:,0:1]),dim=1)
        v_noise_s=torch.cat((v_nois,v_nois[0:1,:]),dim=0)
        self.u_noise_f = u_noise
        self.v_noise_f = v_noise 
        return torch.mean(u_noise_s**2+v_noise_s**2)/2
    
    def _Wlt_stream_func (self, dt):
        psi,kappa0,spectre0= Wlt_psi(self.a1, self.J, self.alpha, self.beta, dt, self.L, self.dx, self.dy, self.N_rec, self.device)
        U,V = compute_velocity(psi ,self.dx, self.dy)
        return psi,U,V,kappa0,spectre0
    
    def _generate_folder(self, add_diss, folder):
        if add_diss:
            chemin_dossiers =f"{folder}_{self.alpha}_nu"
            create_mkdir_or_not([chemin_dossiers])
        else: 
            chemin_dossiers =f"{folder}_{self.alpha}"
            create_mkdir_or_not([chemin_dossiers])
        print('chemin_dossiers',chemin_dossiers)
            
        chemin_new_dossiers =chemin_dossiers+"/U/"
        chemin_new_dossier =chemin_dossiers+'/V/'
        chemin_new_dossier_plt =chemin_dossiers+'/spec_UV/'
        create_mkdir_or_not([chemin_new_dossiers])
        create_mkdir_or_not([chemin_new_dossier])
        create_mkdir_or_not([chemin_new_dossier_plt])
        
        return chemin_new_dossiers, chemin_new_dossier, chemin_new_dossier_plt
    
    def _initiate(self):
        q_over_f00 = torch.from_numpy(np.load(self.data_file, allow_pickle=True)).unsqueeze(0).to(self.device) 
        self.q_0 = q_over_f00.cpu().numpy().copy()
        self.q_over_f0 = q_over_f00.clone()
    
    def save_data(self, filename):
        np.save(self.folder_U + filename, self.q_over_f0[0][0].cpu().numpy()) 
        plt.imsave(self.folder_U + filename+'.jpg', self.q_over_f0[0][0].cpu().numpy(),vmin=-8, vmax=8)
        
        np.save(self.folder_V + filename , self.q_over_f0[0][1].cpu().numpy()) 
        plt.imsave(self.folder_V + filename +'.jpg', self.q_over_f0[0][1].cpu().numpy(),vmin=-8, vmax=8)
    
    def step_0(self):
        self._initiate()
        self.save_data('0')
    
    def compute_noises(self):
        _, u_noise, v_noise, _, _= self._Wlt_stream_func(self.dt) 
        u_nois,v_nois = u_noise.squeeze(0).squeeze(0),v_noise.squeeze(0).squeeze(0) 
        u_noise_s = torch.cat((u_nois,u_nois[:,0:1]),dim=1)
        v_noise_s = torch.cat((v_nois,v_nois[0:1,:]),dim=0)
        
        return u_nois, u_noise, u_noise_s, v_nois, v_noise, v_noise_s
    
    def compute_time_derivatives(self, u_noise, v_noise, nu, zfbc):
        dt0_q_over_f0  =  -self.rand_adv( self.q_over_f0, u_noise , v_noise ) 
        dt_q= F.pad(dt0_q_over_f0 , (1,1,1,1))+nu*self.var_laplacian_h(self.q_over_f0, zfbc)
        return dt_q #F.pad(dt0_q_over_f0 , (1,1,1,1)) # condition periodique
    
    def step(self, u_noise, v_noise, mu, zfbc): 
        """ Time itegration with SSPRK3 scheme."""   
        dt0_q_over_f0 = self.compute_time_derivatives(u_noise,v_noise,mu,zfbc)
        self.q_over_f0 +=  self.dt * dt0_q_over_f0  
        
        dt1_q_over_f0   =  self.compute_time_derivatives(u_noise, v_noise, mu, zfbc) 
        self.q_over_f0 += ( self.dt/4) * (dt1_q_over_f0 - 3*dt0_q_over_f0) 
        
        dt2_q_over_f0 =  self.compute_time_derivatives(u_noise, v_noise, mu, zfbc)  
        self.q_over_f0 += ( self.dt/12) * (8*dt2_q_over_f0  - dt1_q_over_f0  - dt0_q_over_f0 )
        
    def run(self):
        arr_kwargs = {'dtype':torch.float64, 'device': self.device}
        
        self.a1 = self.a0/self.a_norm
        n_steps=int(self.T/self.dt)
        print('n_steps',n_steps)
        
        start = time.time()
        self.rand_adv = torch.jit.trace(arakawa_adv, (self.q_over_f0, self.u_noise_f, self.v_noise_f))
        
        alpha_bc=0.2 
        zfbc = alpha_bc / (1. + 0.5*alpha_bc)
        zfbc = torch.tensor( zfbc, **arr_kwargs) 
        self.var_laplacian_h = torch.jit.trace(laplacian_h, (self.q_over_f0, zfbc)) 
        end = time.time()
        print(f"Time for tracing rand_adv: {end - start:.2f} seconds")
        
        _, _, u_noise_s, _, _, v_noise_s = self.compute_noises()
        nu=compute_nu(u_noise_s, v_noise_s, self.dx, self.dy, self.dt)
        
        for n in range(1, 5000):
            u_nois, u_noise, _, v_nois, v_noise, _ = self.compute_noises()
            
            self.step(u_noise /self.dx ,v_noise /self.dy ,nu, zfbc )
            
            if n%1000 == 0:
                plot_spec(self.q_over_f0, self.q_0, u_nois, v_nois, self.dx.cpu().numpy(), self.dy.cpu().numpy(),n,self.folder_spec_UV)
                self.save_data(f'{n}')
            elif n == n_steps:
                plot_spec(self.q_over_f0, self.q_0, u_nois, v_nois, self.dx.cpu().numpy(), self.dy.cpu().numpy(),n,self.folder_spec_UV)
                self.save_data(f'{n}')
            
            del u_nois, v_nois, u_noise, v_noise
        
if __name__ == "__main__":
    start_time = time.time()
    device = get_device(gpu_index=1)
    
    fichier0="/Users/mctallamakou/Documents/Mathese2023_2026/Programmations0/DATAs/DATAS_PIV/Vitesse_2D_Devis/composante_UV/B0478_UV.npy"
    
    add_diss = True
    folder = "/media/HDD1/Encodage/Encodage_Solve_MSPDE_alpha"
    #create_mkdir_or_not([folder])
    
    mspde = MSPDE(fichier0, add_diss, folder)
    print('chemin_dossiers',mspde.folder_U)
    
    mspde.step_0()
    
    mspde.run()
    
    end_time = time.time()
    execution_time = end_time - start_time  # Calculer le temps d'exécution
    print(f"Temps d'exécution : {execution_time:.4f} secondes")