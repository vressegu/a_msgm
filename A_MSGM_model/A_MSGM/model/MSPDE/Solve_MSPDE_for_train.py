import time
from matplotlib import pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from model.MSPDE.Get_device import get_device
from model.MSPDE.create_mkdir_or_not import create_mkdir_or_not
from model.MSPDE.plot_spectrum import plot_spec
from model.MSPDE.sigma_f import sigma_f
from model.MSPDE.sigmadbt_wlt_function import Wlt_psi, compute_nu, compute_velocity
from sklearn.neighbors import KernelDensity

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

class Forward_SPDE:
    def __init__(self,data, T,  rand_adv,
				 var_laplacian_h, add_diss=False, if_drift=True, folder=None): 
        self.device = data.device # get_device(gpu_index=1)

        self.q_over_f0 = data
        self.q_0 = data.clone()
        arr_kwargs = {'dtype':torch.float64, 'device': self.device}
        self.r_0 = torch.linalg.norm(self.q_0.view(self.q_0.shape[0], -1), dim=1 )
        # print("rt forward",self.r_0)
        self.q_over_f00=F.pad(self.q_over_f0 , pad=(1,1,1,1), mode='circular' )



        self.add_diss=add_diss

        self.if_drift=if_drift
        
       
        self.dx=0.18330300000000221*1e-3
        self.dy=0.18330200000000474*1e-3
        self.dt=1*1e-7
        self.a0 = 5e-2
        
        self.T = T.clone().detach().to(self.device) if isinstance(T, torch.Tensor) else torch.tensor(T, **arr_kwargs)
        # Taille physique du domaine carré 66×66
        self.nx_grid =self.q_over_f0.shape[-1] +2
        self.ny_grid = self.q_over_f0.shape[-2] +2
        self.L = self.nx_grid * self.dx    # ~1.2e-2 m — taille physique du domaine
        # print(f"Paramètres physiques :   dx={self.dx:.2e} m, dy={self.dy:.2e} m, dt={self.dt:.2e} s, a0={self.a0:.2e} m²/s, L={self.L:.2e} m")
        self.dg_eps   = 0.5
        self.dg_omega = 2 * np.pi / (100 * self.dt)  # rad/s
        #self.A     = self.a0.cpu().numpy()  #/ np.pi
        self.A     = self.a0 *1e1#/ np.pi


        self.dx = torch.tensor( self.dx, **arr_kwargs)
        self.dy = torch.tensor( self.dy, **arr_kwargs)
        self.dt = torch.tensor( self.dt, **arr_kwargs)
        self.a0 = torch.tensor( self.a0, **arr_kwargs)
        self.dT=torch.tensor(1.0, **arr_kwargs) 
        self.a1=torch.tensor(1., **arr_kwargs)

        self.J=5#8
        self.alpha =1
        self.beta =1
        self.L= 4096
        self.N_rec=5#8
        
        self.a_norm = self._init_a_norm() 
        
        self._initiate(data)
   

        self.rand_adv=rand_adv
        self.var_laplacian_h=var_laplacian_h

        # self.dg_eps   = 0.5
        # self.dg_omega = 2 * np.pi / (100 * self.dt)  # rad/s
        # #self.A     = self.a0.cpu().numpy()  #/ np.pi
        # self.A     = self.a0 *1e1#/ np.pi
       

    def _init_a_norm(self):
        u_nois, v_nois = self._Wlt_stream_func(self.dt)  
        u_noise_s = torch.cat((u_nois, u_nois[:, :,:, 0:1]), dim=3)
        v_noise_s = torch.cat((v_nois, v_nois[:,:, 0:1, :]), dim=2)
        self.u_noise_f = u_nois
        self.v_noise_f = v_nois 
        return torch.mean(u_noise_s**2+v_noise_s**2)*self.dt /2
    
    
    def _Wlt_stream_func (self, dt):
        dbt=torch.randn((self.q_over_f0.shape[0], 1, 32, 32),device=self.device)* torch.sqrt(dt) 
        sigma_dbt=sigma_f(dbt, self.a1, self.J, self.alpha, self.beta,     self.dx, self.dy,  self.device)
        # print("sigma_dbt", sigma_dbt.shape)
        sigma_dbt=F.pad(sigma_dbt , pad=(1,1,1,1), mode='circular' )
        stream_f=sigma_dbt / dt 
        U,V = compute_velocity(stream_f ,self.dx, self.dy) 
        return  U,V 
    
    def _generate_folder(self, add_diss, folder):
        if add_diss:
            chemin_dossiers =f"{folder}_{self.alpha}_nu" 
        else: 
            chemin_dossiers =f"{folder}_{self.alpha}" 
            
        chemin_new_dossiers =chemin_dossiers+"/U/"
        chemin_new_dossier =chemin_dossiers+'/V/'
        chemin_new_dossier_plt =chemin_dossiers+'/spec_UV/'
        create_mkdir_or_not([chemin_new_dossiers])
        create_mkdir_or_not([chemin_new_dossier])
        create_mkdir_or_not([chemin_new_dossier_plt])
        
        return chemin_new_dossiers, chemin_new_dossier, chemin_new_dossier_plt
    
    def _initiate(self,q_over_f00): 
        self.q_0 = q_over_f00.cpu().numpy().copy()
        self.q_over_f0 = q_over_f00.clone().to(self.device)
    
    def save_data(self, filename):
        np.save(self.folder_U + filename, self.q_over_f0[0][0].cpu().numpy()) 
        # plt.imsave(self.folder_U + filename+'.jpg', self.q_over_f0[0][0].cpu().numpy(),vmin=-8, vmax=8)

    def save_data_i(self, filename,ti):
        np.save(self.folder_U + filename, self.q_over_f0[ti][0].cpu().numpy()) 
        # plt.imsave(self.folder_U + filename+'.jpg', self.q_over_f0[ti][0].cpu().numpy(),vmin=-8, vmax=8)
 
    
    def step_0(self):
        #self._initiate()
        self.save_data('0')
    
    def compute_noises(self):
        u_noise, v_noise= self._Wlt_stream_func(self.dt) 
        # _, u_noise, v_noise, _, _= self._Wlt_stream_func(self.dt) 
        u_nois,v_nois = u_noise.squeeze(0).squeeze(0),v_noise.squeeze(0).squeeze(0) 
        u_noise_s = torch.cat((u_nois, u_nois[:, :,:, 0:1]), dim=3)
        v_noise_s = torch.cat((v_nois, v_nois[:,:, 0:1, :]), dim=2)
        
        return u_nois, u_noise, u_noise_s, v_nois, v_noise, v_noise_s
    def _double_gyre_from_streamfunc(self, t_val):
        """
        ψ → (u, v) via compute_velocity — même pipeline que le bruit wavelet.
        div_discrete ≈ 2e-6 ✅
        """
        dx_np = self.dx.cpu().numpy()
        dy_np = self.dy.cpu().numpy()
        L     = self.L
        # self.A     = self.a0.cpu().numpy() *1e1#/ np.pi

        nx, ny = self.nx_grid, self.ny_grid
        x = np.linspace(0.0, (nx-1)*dx_np, nx)
        y = np.linspace(0.0, (ny-1)*dy_np, ny)
        X, Y = np.meshgrid(x, y)

        xn = X / L
        yn = Y / L

 
        a_t = 1/ (100 * self.dt.cpu().numpy()) 
        b_t = 1/ (100 * self.dt.cpu().numpy()) 
 

        # Stream function (ny, nx)
        psi_np  = self.A * np.sin(2*np.pi * (xn- a_t * t_val)) * np.sin(2*np.pi * (yn-b_t * t_val))
 
        psi_t   = torch.from_numpy(psi_np).unsqueeze(0).unsqueeze(0).to(self.device) 
        psi_pad =psi_t# F.pad(psi_t, pad=(1,1,1,1), mode='circular')   # (1,1,68,68)
 
        u_f, v_f = compute_velocity(psi_pad, self.dx, self.dy) 

        return u_f, v_f
    def compute_time_derivatives(self,n, u_noise, v_noise, nu ):
        # print("sigma_dbt", u_noise.shape,v_noise.shape)
        dt0_q_over_f0  =  -self.rand_adv( self.q_over_f00, u_noise  , v_noise ) 
        if self.add_diss: 
            dt_q= dt0_q_over_f0 +nu*self.var_laplacian_h(self.q_over_f00)
        else:
            dt_q= dt0_q_over_f0 
        
        t_val  = self.t.cpu().numpy() if isinstance(self.t, torch.Tensor) else float(self.t)
        u_f, v_f = self._double_gyre_from_streamfunc(t_val)
        # print("u_f", u_f.shape,v_f.shape)
        adv_gyre = -self.rand_adv(self.q_over_f00, u_f / self.dx, v_f / self.dy)

        
        #ADV + DRIFT
        if self.if_drift:
            dt_q= dt_q+adv_gyre
        else:
            dt_q= dt_q
        
        return dt_q  
 
    # =========================================================================
    # Intégration temporelle SSPRK3
    # =========================================================================

    def _normalize_q(self):
        """Renormalise q pour conserver la norme initiale."""
        r_T = torch.linalg.norm(self.q_over_f0.view(self.q_over_f0.shape[0], -1), dim=1)
        self.q_over_f0 = self.q_over_f0 * (self.r_0 / r_T).view(-1, 1, 1, 1)
        self.q_over_f00 = F.pad(self.q_over_f0, pad=(1, 1, 1, 1), mode='circular')

    def step(self, n, u_noise, v_noise, nu):
        # print("Step", n, "Time", self.t.item())
        """Schéma SSPRK3."""
        # Étape 1
        k0 = self.compute_time_derivatives(n, u_noise, v_noise, nu)
        self.q_over_f0 += self.dt * k0
        dt0=self.dt
        self.t+= dt0
        # print("Step", n, "Time", self.t.item())
        self._normalize_q()

        # Étape 2
        k1 = self.compute_time_derivatives(n, u_noise, v_noise, nu)
        self.q_over_f0 += (self.dt / 4.0) * (k1 - 3.0 * k0)
        dt1=-self.dt / 2.0
        self.t+= dt1
        # print("Step", n, "Time", self.t.item())
        self._normalize_q()

        # Étape 3
        k2 = self.compute_time_derivatives(n, u_noise, v_noise, nu)
        self.q_over_f0 += (self.dt / 12.0) * (8.0 * k2 - k1 - k0)
        self._normalize_q()

        
 

    def run_sample_step(self):
        # start = time.time()
        q_t_b=torch.zeros_like(self.q_over_f0 )
        arr_kwargs = {'dtype':torch.float64, 'device': self.device}
        
        self.a1 = self.a0/self.a_norm
        # print("a1", self.a1)
        n_steps = (self.T / self.dt ).long()
        # print("n_steps", n_steps)
        
        u_nois, self.u_noise, u_noise_s, v_nois, self.v_noise, v_noise_s = self.compute_noises()
        if self.add_diss: 
            nu=compute_nu(u_noise_s, v_noise_s, self.dx, self.dy, self.dt)
        else:
            nu=''

        if n_steps.max().item() == 0:
            u_nois, self.u_noise, _, v_nois, self.v_noise, _ = self.compute_noises()
            q_t_b=self.q_over_f0
        else: 
            if (n_steps == 0).any():
                u_nois, self.u_noise, _, v_nois, self.v_noise, _ = self.compute_noises()
                indice = (n_steps == 0).nonzero(as_tuple=True)[0]
                q_t_b[indice]=self.q_over_f0[indice]
            for n in range( n_steps.max().item()):
                    self.t = n * self.dt
                    u_nois, self.u_noise, _, v_nois, self.v_noise, _ = self.compute_noises()
                    
                    self.step(n,self.u_noise /self.dx ,self.v_noise /self.dy ,nu )
                    for i in range(len(n_steps)):
                        
                        if n+1==n_steps[i] :
                            q_t_b[i]=self.q_over_f0[i]
        #                     if n+1==n_steps.max().item():
        #                         k=i
        #     output_path="/media/HDD1/Resultats/Projet_git_results/DIFF_WITH_DRIFT_23_03_2026/new/"
        # plt.figure()
        # plt.subplot(1, 2, 1)
        # plt.imshow(q_t_b[k][0].cpu().numpy(), vmin=-4, vmax=4, extent=[-2, 2, -2, 2])
        # plt.axis('off')

        # plt.subplot(1, 2, 2)
        # plt.imshow(self.q_0[k][0], vmin=-4, vmax=4, extent=[-2, 2, -2, 2])
        # plt.axis('off')

        # plt.savefig(output_path + str(n_steps.max().item()) + "_img.jpg", bbox_inches='tight', pad_inches=0)
        # plt.close()
        del u_nois, v_nois, self.u_noise, self.v_noise
        return q_t_b
                        
        
            
            
            
            

 
 