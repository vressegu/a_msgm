

import time
from matplotlib import pyplot as plt
import numpy as np
import torch.nn.functional as F
import torch
from sklearn.neighbors import KernelDensity
# import matplotlib.pyplot as plt
import imageio
import io
# import numpy as np
from model.MSPDE.plot_spectrum import plot_spec

from model.MSPDE.sigmadbt_wlt_function import Wlt_psi, compute_velocity,compute_nu
from model.MSPDE.Get_device import get_device
from model.MSPDE.sigma_f import sigma_f
from torch    import cat, exp, from_numpy, no_grad, randn, randn_like, tensor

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

 

class Backward_SPDE(torch.nn.Module):
    # def __init__(self, drift_a,q_t,t,T,i,q_0 ):
    def __init__(self,  dttt, img, continuous_t, scla_time,indices,  final_time,device  ):
    # def __init__(self,  img, continuous_t, scla_time,indices,  final_time,device  ):
        
        self.q_t=img
        self.q_tt=F.pad(self.q_t , pad=(1,1,1,1), mode='circular' )
        self.continuous_t=continuous_t
        self.scla_time=scla_time
        self.final_time=final_time
        self.indices=indices
        
        self.device =  device
        self.arr_kwargs = {'dtype':torch.float64, 'device': self.device} 
        self.q_0 = img.clone()
        self.r_0=torch.linalg.norm(self.q_0 .view(self.q_0.shape[0], -1), dim=1 )
        self.q_00=F.pad(self.q_0 , pad=(1,1,1,1), mode='circular' )

        
       
        self.a0 = 5e-2
        # print("dttt : \n")
        # print( dttt ,"\n")
        # print( dttt[0] ,"\n")
        # print( dttt.shape)
        # self.dt= dttt[0]
        self.dt=1*1e-7
        self.A     = self.a0 *1e1#/ np.pi
        self.dt = torch.tensor( self.dt, **self.arr_kwargs)
        self.a0 = torch.tensor( self.a0, **self.arr_kwargs)
        self.a1=torch.tensor(1., **self.arr_kwargs)
        self.a_ga=torch.tensor(1., **self.arr_kwargs)
        self.dT=torch.tensor(1.0, **self.arr_kwargs) 
        self.T = 0.04404017864245354
        self.dx=0.18330300000000221*1e-3
        self.dy=0.18330200000000474*1e-3
        
        self.alpha =1#11/3
        self.beta =1
        self.J=5#8

        self.nx_grid = self.q_0.shape[-1] +2
        self.ny_grid = self.q_0.shape[-2] +2
        self.L = self.nx_grid * self.dx    # ~1.2e-2 m — taille physique du domaine
        # print(f"Paramètres physiques :   dx={self.dx:.2e} m, dy={self.dy:.2e} m, dt={self.dt:.2e} s, a0={self.a0:.2e} m²/s, L={self.L:.2e} m")
        self.dg_eps   = 0.5
        self.dg_omega = 2 * np.pi / (100 * self.dt)  # rad/s

        
         
        self.dx = torch.tensor( self.dx, **self.arr_kwargs)
        self.dy = torch.tensor( self.dy, **self.arr_kwargs)
         
        self.a_norm = self._init_a_norm_dbt()
        # print('test v_noise_f',self.v_noise_f.unsqueeze(1).shape,'\n') 
        # print('test u_noise_f',self.u_noise_f.unsqueeze(1).shape,'\n') 
        # print('test self.q_t',self.q_t.shape,'\n') 
        self.rand_adv = torch.jit.trace(arakawa_adv, (self.q_tt, self.u_noise_f, self.v_noise_f))
        self.add_diss=False

        
        self.var_laplacian_h = torch.jit.trace(laplacian_h_nobc, (self.q_tt )) 

    # def _init_a_norm_dbt(self):
    #     u_noise, v_noise = self._Wlt_stream_func(self.dT) 
    #     u_nois,v_nois=u_noise.squeeze(0).squeeze(0),v_noise.squeeze(0).squeeze(0) 
    #     u_noise_s=torch.cat((u_nois,u_nois[:,0:1]),dim=1)
    #     v_noise_s=torch.cat((v_nois,v_nois[0:1,:]),dim=0)
    #     self.u_noise_f = u_noise
    #     self.v_noise_f = v_noise 
    #     # print("u_noise, v_noise",self.u_noise_f.shape, self.v_noise_f.shape)
    #     return torch.mean(u_noise_s**2+v_noise_s**2)/2
    def _init_a_norm_dbt(self):
        u_nois, v_nois = self._Wlt_stream_func(self.dt)  
        print("u_nois shape", u_nois.shape)
        # u : on ajoute une colonne (dim=2)
        u_noise_s = torch.cat((u_nois, u_nois[:, :,:, 0:1]), dim=3)
        # print("v_nois shape", v_nois.shape)
        # v : on ajoute une ligne (dim=1)
        v_noise_s = torch.cat((v_nois, v_nois[:,:, 0:1, :]), dim=2)
        self.u_noise_f = u_nois
        self.v_noise_f = v_nois 
        return torch.mean(u_noise_s**2+v_noise_s**2)*self.dt /2
    
    def _Wlt_stream_func (self, dt):
        dbt=torch.randn((self.q_t.shape[0], 1, 32, 32),device=self.device)* torch.sqrt(dt)
        # dbt=torch.randn((1, 1, 32, 32),device=self.device)* torch.sqrt(dt)
        sigma_dbt=sigma_f(dbt, self.a1, self.J, self.alpha, self.beta,     self.dx, self.dy,  self.device)
        stream_f=sigma_dbt / dt
        stream_f=F.pad(stream_f , pad=(1,1,1,1), mode='circular' )
        U,V = compute_velocity(stream_f ,self.dx, self.dy)
        return  U,V 
    
    
    def sigma_f_dBt(self):
        self.a1 = self.a0/self.a_norm
        u_noise, v_noise = self._Wlt_stream_func(self.dt) 
        return u_noise, v_noise
    
    # def coefdiff_gq_dbt(self):
    #     self.u_noise, self.v_noise=self.sigma_f_dBt()
    #     sigma_dot_grad_q_dbt=   - self.rand_adv( self.q_t, self.u_noise.unsqueeze(1)/self.dx,self.v_noise.unsqueeze(1)/self.dy)
        
    #     return sigma_dot_grad_q_dbt
    
    def coefdiff_gq_dbt(self,u_noise,v_noise): 
        # print('u_noise.unsqueeze(1)',u_noise.unsqueeze(1).shape,'\n') 
        # print('v_noise.unsqueeze(1)',v_noise.unsqueeze(1).shape,'\n') 
        # print('self.q_over_f0',self.q_t.shape,'\n') 
        sigma_dot_grad_q_dbt=   - self.rand_adv( self.q_tt,  u_noise /self.dx, v_noise /self.dy)
        # print('sigma_dot_grad_q_dbt',sigma_dot_grad_q_dbt.shape,'\n')
        return sigma_dot_grad_q_dbt
    
   
    def sigma_f_driff (self):
        sigma_driff =sigma_f(self.model_output, self.a1, self.J, self.alpha, self.beta,self.dx, self.dy,  self.device)
        sigma_driff=F.pad(sigma_driff , pad=(1,1,1,1), mode='circular' )
        U,V = compute_velocity(sigma_driff  ,self.dx, self.dy)
        return  U,V 
        
    def driff(self):
        u_sigmadriff,v_sigmadriff =self.sigma_f_driff()
        # print('v_sigmadriff',v_sigmadriff.unsqueeze(1).shape,'\n') 
        # print('u_sigmadriff',u_sigmadriff.unsqueeze(1).shape,'\n') 
        # print('self.q_over_f0',self.q_t.shape,'\n') 
        ga_q  =  - self.rand_adv( self.q_tt, u_sigmadriff /self.dx  , v_sigmadriff /self.dy   )
        # print('ga_q',ga_q.shape,'\n')
        return ga_q
    
    # def compute_time_derivatives(self,  nu, zfbc ):
    #     dt0_q_over_f0  = self.driff() +self.coefdiff_gq_dbt ()
    #     dt_q= F.pad(dt0_q_over_f0 , (1,1,1,1))+nu*self.var_laplacian_h(self.q_t ,self.zfbc)
    #     return dt_q  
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

        # print('xn shape:', xn , '\n yn shape:', yn )
        x2 = 2.0 * xn
        y2 = 2.0 * yn

        # a_t = self.dg_eps * np.sin(self.dg_omega * t_val)
        a_t = 1/ (100 * self.dt.cpu().numpy()) 
        b_t = 1/ (100 * self.dt.cpu().numpy()) 
        # b_t = 1.0 - 2.0 * self.dg_eps * np.sin(self.dg_omega * t_val)
        # fx   = a_t * x2**2 + b_t * x2
        # fy   = a_t * y2**2 + b_t * y2

        # Stream function (ny, nx)
        psi_np  = self.A * np.sin(2*np.pi * (xn- a_t * t_val)) * np.sin(2*np.pi * (yn-b_t * t_val))
        # psi_np  = self.A * np.sin(np.pi * fx) * np.sin(np.pi * yn)+self.A * np.sin(np.pi * xn) * np.sin(np.pi * fy)

        # Même pipeline que _Wlt_stream_func
        psi_t   = torch.from_numpy(psi_np).unsqueeze(0).unsqueeze(0).to(self.device) 
        psi_pad =psi_t# F.pad(psi_t, pad=(1,1,1,1), mode='circular')   # (1,1,68,68)

        # compute_velocity retourne (1,1,68,67) et (1,1,67,68)
        u_f, v_f = compute_velocity(psi_pad, self.dx, self.dy)
        # ✅ PAS de slice :-1 — on garde les shapes tels quels

        return u_f, v_f
    def compute_time_derivatives(self,u_noise,v_noise,  nu,  ):
        dt0_q_over_f0  = self.driff() +self.coefdiff_gq_dbt (u_noise,v_noise)

        if self.add_diss:
            print('add diss')
            dt0_q_over_f0=  dt0_q_over_f0 +nu*self.var_laplacian_h(self.q_tt )
        # dt_q= F.pad(dt0_q_over_f0 , (1,1,1,1))+nu*self.var_laplacian_h(self.q_tt )

        driff=False
        if driff:
            t_val  = self.t.cpu().numpy() if isinstance(self.t, torch.Tensor) else float(self.t)
            u_f, v_f = self._double_gyre_from_streamfunc(t_val)
            adv_gyre = self.rand_adv(self.q_tt, u_f / self.dx, v_f / self.dy)

            dt0_q_over_f0 -= adv_gyre
        return dt0_q_over_f0
    
    # def step(self,   mu, zfbc): 
    #     """ Time itegration with SSPRK3 scheme."""   
    #     dt0_q_over_f0 = self.compute_time_derivatives( mu,zfbc)
    #     self.q_t +=  self.dt * dt0_q_over_f0   
        
    #     dt1_q_over_f0   =  self.compute_time_derivatives(  mu, zfbc) 
    #     self.q_t += ( self.dt/4) * (dt1_q_over_f0 - 3*dt0_q_over_f0) 

    #     dt2_q_over_f0 =  self.compute_time_derivatives(  mu, zfbc) 
    #     self.q_t += ( self.dt/12) * (8*dt2_q_over_f0  - dt1_q_over_f0  - dt0_q_over_f0 )
    def step(self, u_noise,v_noise,  mu ): 
        """ Time itegration with SSPRK3 scheme."""   
        dt0_q_over_f0 = self.compute_time_derivatives( u_noise,v_noise,mu)
        self.q_t +=  self.dt * dt0_q_over_f0 
        r_T = torch.linalg.norm(self.q_t.view(self.q_t.shape[0], -1), dim=1 )
        self.q_t=self.q_t*self.r_0.view(-1, 1, 1, 1)/r_T.view(-1, 1, 1, 1)
        self.q_tt=F.pad(self.q_t , pad=(1,1,1,1), mode='circular' ) 
        
        dt1_q_over_f0   =  self.compute_time_derivatives( u_noise,v_noise, mu ) 
        self.q_t += ( self.dt/4) * (dt1_q_over_f0 - 3*dt0_q_over_f0) 
        r_T = torch.linalg.norm(self.q_t.view(self.q_t.shape[0], -1), dim=1 )
        self.q_t=self.q_t*self.r_0.view(-1, 1, 1, 1)/r_T.view(-1, 1, 1, 1)
        self.q_tt=F.pad(self.q_t , pad=(1,1,1,1), mode='circular' )

        dt2_q_over_f0 =  self.compute_time_derivatives( u_noise,v_noise, mu ) 
        self.q_t += ( self.dt/12) * (8*dt2_q_over_f0  - dt1_q_over_f0  - dt0_q_over_f0 )
        r_T = torch.linalg.norm(self.q_t.view(self.q_t.shape[0], -1), dim=1 )
        self.q_t=self.q_t*self.r_0.view(-1, 1, 1, 1)/r_T.view(-1, 1, 1, 1)
        self.q_tt=F.pad(self.q_t , pad=(1,1,1,1), mode='circular' )


        r_T = torch.linalg.norm(self.q_t.view(self.q_t.shape[0], -1), dim=1 )
        # print("r_T",r_T)


    def Mu(self,u_noise, v_noise):
        u_noise, v_noise= self._Wlt_stream_func(self.dt) 
        u_nois,v_nois = u_noise.squeeze(0).squeeze(0),v_noise.squeeze(0).squeeze(0) 
        u_noise_s = torch.cat((u_nois,u_nois[:,0:1]),dim=1)
        v_noise_s = torch.cat((v_nois,v_nois[0:1,:]),dim=0)
        nu=compute_nu(u_noise_s, v_noise_s, self.dx, self.dy, self.dt) 
        return  nu
    
    # def compute_noises(self):
    #     u_noise, v_noise= self._Wlt_stream_func(self.dt) 
    #     u_nois,v_nois = u_noise.squeeze(0).squeeze(0),v_noise.squeeze(0).squeeze(0) 
    #     u_noise_s = torch.cat((u_nois,u_nois[:,0:1]),dim=1)
    #     v_noise_s = torch.cat((v_nois,v_nois[0:1,:]),dim=0)
    #     self.nu=compute_nu(u_noise_s, v_noise_s, self.dx, self.dy, self.dt)
    #     print('self',self.nu)
    #     return u_nois, u_noise, u_noise_s, v_nois, v_noise, v_noise_s
    
    def run_sample(self): 
 
            coefdiff=self.coefdiff_gq_dbt( )
            coefdiff=F.pad(coefdiff , (1,1,1,1))
            self.step(self.u_noise/self.dx ,self.v_noise /self.dy ,mu='',   )
            n=self.numiter
            self.folder_spec_UV="/media/HDD1/Resultats/Projet_git_results/MSGM_backward/"
            if n%10==0:
                # print('\n',"self.numiter=",self.numiter)
                # print("max self.q_0 ",repr(torch.max(self.q_0).item()))
                plot_spec(self.q_t.cpu().numpy(), self.q_0.cpu().numpy(), self.u_noise.squeeze(0).cpu() , self.v_noise.squeeze(0).cpu() , self.dx.cpu().numpy(), self.dy.cpu().numpy(),n,self.folder_spec_UV)
                # print("max self.q_t ", repr(torch.max(self.q_t).item()))     
            # print(repr(torch.max(self.q_t).item()))
            q_t_b=self.q_t.clone()

             
            return q_t_b
            
        
        
        
        
    # def run_sample_loop(self, model, model_kwargs,  fps=15):

    #     video_path="/media/HDD1/Resultats/MSGM_results_Mai/Save_bacward/video backward/msgm_drift_backward_sd_1024.mp4"
    #     print(f"🎬 Génération vidéo : {video_path}  ({self.scla_time.shape[-1]} steps, {fps} fps)")
    #     u_noise, v_noise = self.sigma_f_dBt()
    #     nu = self.Mu(u_noise, v_noise) if self.add_diss else ''
    #     frames = []

    #     num_fig=self.q_0.shape[0]
    #     # fig, axes = plt.subplots(1, num_fig+1, figsize=(12, 4), squeeze=False)
    #     # ── Créer figure + colorbar UNE SEULE FOIS avant la boucle ──
    #     from mpl_toolkits.axes_grid1 import make_axes_locatable
    #     import matplotlib.pyplot as plt

    #     fig, axes = plt.subplots(1, num_fig, figsize=(15, 5), squeeze=False)
    #     # axes[0, num_fig].axis('off')
    #     ims = []
    #     for b in range(num_fig):
    #         im = axes[0, b].imshow(self.q_0[b, 0].cpu().numpy(), vmin=-3, vmax=3, origin='lower')
    #         axes[0, b].set_title(rf"$\mathrm{{sample}}\ {b}$", fontsize=12)
    #         axes[0, b].axis('off')
    #         ims.append(im)

    #     plt.tight_layout()
    #     # ── Colorbar centrée sur toute la figure ──
    #     fig.subplots_adjust(right=0.92)
    #     cax = fig.add_axes([0.94, 0.15, 0.015, 0.7])   # [left, bottom, width, height]
    #     cbar = fig.colorbar(ims[0], cax=cax, label=r"$q_t(x)$")
        

    #     # ── Boucle : on met juste à jour les données ──
    #     frames = []
    #     for i in range(self.scla_time.shape[-1]):
    #         with no_grad():
    #             # self.t = self.final_time - self.continuous_t[:, i][0]
    #             self.t = self.continuous_t[:, i][0]
    #             print("Time step {}/{}  (t={:.2e} s)".format(i+1, self.scla_time.shape[-1], self.continuous_t[0,i].item()))
    #             self.model_output = model(self.q_t, self.scla_time[:, i], **model_kwargs)
    #             u_noise, v_noise = self.sigma_f_dBt()
    #             self.step(u_noise, v_noise, mu=nu)

    #         # Mettre à jour le titre
    #         fig.suptitle(
    #             rf"Backward sampling of ${num_fig}$ samples" + "\n" +
    #             rf"$\mathrm{{step}}\ {self.scla_time.shape[-1]-i-1},\ t = {self.continuous_t[0,i].item():.2e}\ s$",
    #             fontsize=14
    #         )

    #         # Mettre à jour les images sans recréer la colorbar ✅
    #         for b in range(num_fig):
    #             data = self.q_t[b, 0].cpu().numpy() if i == 0 else self.q_t[b, 0].cpu().numpy()
    #             ims[b].set_data(data)   # ← juste update les pixels

    #         buf = io.BytesIO()
    #         fig.savefig(buf, format='png', dpi=100)
    #         buf.seek(0)
    #         frames.append(imageio.imread(buf))

    #     plt.close(fig)
 

    #     imageio.mimsave(video_path, frames, fps=fps)
    #     print(f"✅ {video_path} sauvegardé ({len(frames)} frames)")

    #     return self.q_t.clone()



    def run_sample_loop(self,model,model_kwargs):
        
            u_noise, v_noise=self.sigma_f_dBt( )
            if self.add_diss:
                nu=self.Mu( u_noise, v_noise)
                print("nu",nu)
            else:
                nu=''
            for i in range( self.scla_time.shape[-1]):
                with no_grad():
                    self.t =  self.continuous_t[:,i][0]
                    self.model_output = model(self.q_t,  self.scla_time[:,i] , **model_kwargs)
                    u_noise, v_noise=self.sigma_f_dBt( )
                    self.step(u_noise, v_noise, mu= nu,  )
            q_t_b=self.q_t.clone()
            return q_t_b

   