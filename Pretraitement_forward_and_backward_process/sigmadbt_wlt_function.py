#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 20 09:40:01 2024

@author: acta
"""

import numpy as np 
import torch 
import pywt
from pytorch_wavelets import DWTForward, DWTInverse
#from compute_spectrum import PSD
from compare_result import reduce_approx_result
from compute_spectrum import PSD 
from Get_device import get_device
import matplotlib.pyplot as plt
# plt.rcParams['text.usetex'] = False
# plt.rcParams['font.family'] = 'sans-serif'
# plt.rcParams['font.sans-serif'] = ['Arial']

# plt.ion()


from spec_fourier_wavelet2D import spectrum_w_2d,spectrum_w_2d0

def spectrum_model_scale(j, alpha, beta):
    """
    Modèle du spectre en fonction de l'échelle j (2^j).
    """
    return 2**(alpha * j + beta)
 
########################################################################################

def Wlt_psi0(a0, J, alpha, beta, dt, L, dx, dy, N_rec, device):
    spectre0 = []
    kappa0 = []
    stream_func = []
    
    
    # Taille initiale pour Approx_j 
    npx =  int(2 ** (0))  
    print(npx)
    # Approx_j = 10e-4*torch.ones((1, 1, npx, npx), device=device)  # Tenseur 4D pour compatibilité avec DWTInverse
    Approx_j = torch.zeros((1, 1, npx, npx), device=device)
    for jj in range(J):
        # print(f'Pour le niveau d echelle j={J-jj}, j ai une image de taille 2^{jj}') 
        npx = int(2 **jj)  
        Nj = int(3 * ((npx)  ** 2)) 
        epsilon = torch.randn(Nj, device=device)
        wlt_phi_dbt_norm = epsilon * torch.sqrt(dt)
        
        # Calcul des fréquences kx et ky
        kx, ky = (2 * torch.pi) / ((2 ** (J-jj)) * dx), (2 * torch.pi) / ((2 ** (J-jj)) * dy)
        
        kappa_j = torch.minimum(kx, ky) 
        kappa0.append(kappa_j)
        
        # Calcul du spectre
        # coef_s = kappa_j * (3 / 4) / Nj
        coef_s = 2**jj / (Nj)
        coef_s = torch.tensor(coef_s, device=device)
        spectrum_j = spectrum_model_scale(  (J-jj), alpha, beta)
        spectrum_j = a0 * spectrum_j#*(2**(j + 1))
        # spectre0.append(spectrum_j)
        
        spectrum = coef_s * spectrum_j
        spectre0.append(spectrum)
        wlt_phi_dbt = torch.sqrt(spectrum) * wlt_phi_dbt_norm
        
        assert len(epsilon) == len(wlt_phi_dbt_norm) == len(wlt_phi_dbt) == Nj, \
            "Les vecteurs n'ont pas la même dimension." 
        sigma_dbt_J_wlt = torch.reshape(wlt_phi_dbt, (3, npx, npx)) 
        coeffs = (
            Approx_j,  # Approximation (forme 4D)
            (
                sigma_dbt_J_wlt.unsqueeze(0).unsqueeze(0),  # Détail horizontal (forme 5D) [1,1,3,nx,nx] 
            )
        )
        
         
        idwt = DWTInverse(wave='db4', mode='periodization').to(device)
        Approx_j = idwt(coeffs)
            
    
    # Stream function
    stream_func = Approx_j / dt 
    spectre0 = torch.flip(torch.tensor(spectre0) , dims=[0])
    kappa0 = torch.flip(torch.tensor(kappa0) , dims=[0])
    # print("stream function",stream_func.size())
    
    return stream_func, kappa0, spectre0

def Wlt_psi00(a0, J, alpha, beta, dt, L, dx, dy, N_rec, device):
    spectre0 = []
    kappa0 = []
    stream_func = []
    
    jj=0
    # Taille initiale pour Approx_j 
    npx =  int(2 **jj)  
    print(npx)
    # Approx_j = 10e-4*torch.ones((1, 1, npx, npx), device=device)  # Tenseur 4D pour compatibilité avec DWTInverse
    # Approx_j = torch.zeros((1, 1, npx, npx), device=device)
    # npx = int(2 **jj)  
    Nj = int(3 * ((npx)  ** 2)) 
    epsilon = torch.randn((1, 1, npx, npx), device=device)
    wlt_phi_dbt_norm = epsilon * torch.sqrt(dt)
    
    # Calcul des fréquences kx et ky
    kx, ky = (2 * torch.pi) / ((2 ** (J-jj)) * dx), (2 * torch.pi) / ((2 ** (J-jj)) * dy)
    
    kappa_j = torch.minimum(kx, ky) 
    kappa0.append(kappa_j)
    
    # Calcul du spectre
    coef_s = kappa_j * (3 / 4) / Nj
    spectrum_j = spectrum_model_scale(  (J-jj), alpha, beta)
    spectrum_j = a0 * spectrum_j#*(2**(j + 1))
    spectre0.append(spectrum_j)
    
    spectrum = coef_s * spectrum_j
    Approx_j = torch.sqrt(spectrum) * wlt_phi_dbt_norm
    print(len(Approx_j))
    # Approx_j=Approx_j* torch.ones((1, 1, npx, npx), device=device)
    for jj in range(J):
        # print(f'Pour le niveau d echelle j={J-jj}, j ai une image de taille 2^{jj}') 
        npx = int(2 **jj)  
        Nj = int(3 * ((npx)  ** 2)) 
        epsilon = torch.randn(Nj, device=device)
        wlt_phi_dbt_norm = epsilon * torch.sqrt(dt)
        
        # Calcul des fréquences kx et ky
        kx, ky = (2 * torch.pi) / ((2 ** (J-jj)) * dx), (2 * torch.pi) / ((2 ** (J-jj)) * dy)
        
        kappa_j = torch.minimum(kx, ky) 
        kappa0.append(kappa_j)
        
        # Calcul du spectre
        coef_s = kappa_j * (3 / 4) / Nj
        spectrum_j = spectrum_model_scale(  (J-jj), alpha, beta)
        spectrum_j = a0 * spectrum_j#*(2**(j + 1))
        spectre0.append(spectrum_j)
        
        spectrum = coef_s * spectrum_j
        wlt_phi_dbt = torch.sqrt(spectrum) * wlt_phi_dbt_norm
        
        assert len(epsilon) == len(wlt_phi_dbt_norm) == len(wlt_phi_dbt) == Nj, \
            "Les vecteurs n'ont pas la même dimension." 
        sigma_dbt_J_wlt = torch.reshape(wlt_phi_dbt, (3, npx, npx)) 
        coeffs = (
            Approx_j,  # Approximation (forme 4D)
            (
                sigma_dbt_J_wlt.unsqueeze(0).unsqueeze(0),  # Détail horizontal (forme 5D) [1,1,3,nx,nx] 
            )
        )
        
         
        idwt = DWTInverse(wave='db4', mode='periodization').to(device)
        Approx_j = idwt(coeffs)
            
    
    # Stream function
    stream_func = Approx_j / dt 
    spectre0 = torch.flip(torch.tensor(spectre0) , dims=[0])
    kappa0 = torch.flip(torch.tensor(kappa0) , dims=[0])
    # print("stream function",stream_func.size())
    
    return stream_func, kappa0, spectre0

def Wlt_psi(a0, J, alpha, beta, dt, L, dx, dy, N_rec, device):
    spectre0 = []
    kappa0 = []
    stream_func = []
    
    
    # Taille initiale pour Approx_j 
    npx =  int(2 ** (0))  
    # print(npx)
    Approx_j = 10e-6*torch.ones((1, 1, npx, npx), device=device)  # Tenseur 4D pour compatibilité avec DWTInverse
    # Approx_j = torch.zeros((1, 1, npx, npx), device=device)
    for jj in range(J):
        # print(f'Pour le niveau d echelle j={J-jj}, j ai une image de taille 2^{jj}') 
        npx = int(2 **jj)  
        Nj = int(3 * ((npx)  ** 2)) 
        epsilon = torch.randn(Nj, device=device)
        wlt_phi_dbt_norm = epsilon * torch.sqrt(dt)
        
        # Calcul des fréquences kx et ky
        kx, ky = (2 * torch.pi) / ((2 ** (J-jj)) * dx), (2 * torch.pi) / ((2 ** (J-jj)) * dy)
        
        kappa_j = torch.minimum(kx, ky) 
        kappa0.append(kappa_j)
        
        # Calcul du spectre
        coef_s = kappa_j * (3 / 4) / Nj
        spectrum_j = spectrum_model_scale(  (J-jj), alpha, beta)
        spectrum_j = a0 * spectrum_j#*(2**(j + 1))
        spectre0.append(spectrum_j)
        
        spectrum = coef_s * spectrum_j
        wlt_phi_dbt = torch.sqrt(spectrum) * wlt_phi_dbt_norm
        
        assert len(epsilon) == len(wlt_phi_dbt_norm) == len(wlt_phi_dbt) == Nj, \
            "Les vecteurs n'ont pas la même dimension." 
        sigma_dbt_J_wlt = torch.reshape(wlt_phi_dbt, (3, npx, npx)) 
        coeffs = (
            Approx_j,  # Approximation (forme 4D)
            (
                sigma_dbt_J_wlt.unsqueeze(0).unsqueeze(0),  # Détail horizontal (forme 5D) [1,1,3,nx,nx] 
            )
        )
        
         
        idwt = DWTInverse(wave='db4', mode='periodization').to(device)
        Approx_j = idwt(coeffs)
            
    
    # Stream function
    stream_func = Approx_j / dt 
    spectre0 = torch.flip(torch.tensor(spectre0) , dims=[0])
    kappa0 = torch.flip(torch.tensor(kappa0) , dims=[0])
    # print("stream function",stream_func.size())
    
    return stream_func, kappa0, spectre0
########################################################################################
def Wlt_stream_func (a0, dt, dx,dy ,device ):
    J=8
    alpha =11/3
    beta =1
    L= 4096
    N_rec=8 
    psi,kappa0,spectre0= Wlt_psi  (a0, J,alpha,beta, dt,L,dx,dy,N_rec, device)
    # U,V = compute_velocity(  torch.from_numpy(psi) ,dx,dy)
    U,V = compute_velocity(psi ,dx,dy)
    return psi,U,V,kappa0,spectre0

########################################################################################



    
def compute_velocity(  psi,dx,dy):
    """Compute geostrophic velocities (u,v) from streamfunction psi."""
    
    return -torch.diff(psi, dim=-1) /  dy, torch.diff(psi, dim=-2) /  dx

 
 

def plot_spec_sdbt_psi( ):
    device = get_device(gpu_index=0) 
    arr_kwargs = {'dtype':torch.float64, 'device': device}
    dx=0.18330300000000221*1e-3
    dy=0.18330200000000474*1e-3
    dt=1*1e-7
    a0 = 5e-2
    # T = torch.tensor( T, **arr_kwargs)
    dx = torch.tensor( dx, **arr_kwargs)
    dy = torch.tensor( dy, **arr_kwargs)
    dt = torch.tensor( dt, **arr_kwargs)
    a0 = torch.tensor( a0, **arr_kwargs) 
    
    psi,u_noise,v_noise,kappa0,spectre0= Wlt_stream_func(1.,torch.tensor(1.0, dtype=torch.float32, device= device),dx,dy ,device)
    u_noise,v_noise=u_noise.squeeze(0).squeeze(0),v_noise.squeeze(0).squeeze(0) 
    u_noise_s=torch.cat((u_noise,u_noise[:,0:1]),dim=1)
    v_noise_s=torch.cat((v_noise,v_noise[0:1,:]),dim=0) 
     
    UV_noise=  u_noise_s**2+v_noise_s**2
    a_norm = torch.mean(UV_noise)/2
    print("a_norm", a_norm,  ) 
    psi,u_noise,v_noise,kappa0,spectre0= Wlt_stream_func(a0/a_norm,dt ,dx,dy ,device ) 
    u_noise,v_noise=u_noise.squeeze(0).squeeze(0),v_noise.squeeze(0).squeeze(0) 
    u_noise_s=torch.cat((u_noise,u_noise[:,0:1]),dim=1) 
    v_noise_s=torch.cat((v_noise,v_noise[0:1,:]),dim=0)  
    UV_noise=  u_noise_s**2+v_noise_s**2 
    a_check = (torch.mean(UV_noise)/2 )* dt 
    print("a_check", a_check,  )
    nu=compute_nu(u_noise_s,v_noise_s,dx,dy,dt)
    print("nu",nu)
    u_noise =torch.cat((u_noise,u_noise[:,0:1]),dim=1) 
    v_noise =torch.cat((v_noise,v_noise[0:1,:]),dim=0)  
    j=8 
    print(psi.device)
    Kj , ewc = spectrum_w_2d(psi, j, dx ,dy ,device)
    kj0 , ewc0 = spectrum_w_2d0(psi.cpu(), j,dx.cpu(),dy.cpu()) 
    
    
    ewc=(spectre0[1]/ewc[1])*ewc
    
    
     
    param = {
        #'nx': nx, # Number of Fourier coef. in x-axis 
        #'ny': ny,  # Number of Fourier coef. in y-axis
        'dx': dx.cpu().numpy(), # Grid spacing in x-axis
        'dy': dy.cpu().numpy(), # Grid spacing in y-axis
    }
    psd = PSD(param,u_noise.cpu().numpy() ,v_noise.cpu().numpy())
    ke_spec00 = psd.ke_spec0(u_noise.cpu().numpy() ,v_noise.cpu().numpy() )/2  
    ke_spec_psi = psd.ke_spec_u(psi.cpu().numpy() )/2 
    
    aaa=psd.kr**(-11/3)
    
    ewc=(ke_spec_psi[1]/ewc[1])*ewc
    aaa = (ewc[1].cpu()/aaa[1])*aaa
    ewc0 = (aaa[1]/ewc0[1])*ewc0
    # spectre0 = (ewc0[1]/spectre0[1])*spectre0
    # ewc=(ke_spec_psi [1]/ewc[1])*ewc
    plt.figure(figsize=(10, 5))
    # plt.loglog(torch.stack(kappa0).cpu().numpy(), spectre0.cpu().numpy(), marker='o', label="Spec_ond (for gen) ")
    plt.loglog(kappa0.cpu().numpy(), spectre0.cpu().numpy(), marker='o', label="Spec_ond (for gen) ")
    plt.loglog(Kj.cpu().numpy(), ewc.cpu().numpy(), marker='o', label=" Spec_ond (after gen) torch")
    plt.loglog(kj0.cpu().numpy(), ewc0.cpu().numpy(), marker='o', label=" Spec_ond (after gen) np")
    plt.loglog(psd.kr, ke_spec_psi ,color='red', marker='o',label='spec_fourier ' )
    plt.loglog(psd.kr, ke_spec00 , color='pink',marker='o',label='spec_uv ' )
    # plt.loglog(psd.kr, aaa, 'k--',marker='o', label='spec k^{- alpha}')  
    plt.title('kinetic energy spectra of the stream function ')
    plt.xlabel('Isotropic wavenumber')
    plt.ylabel('Power spectral density')
    plt.grid(which='both', axis='both')
    plt.legend()
    plt.show()
    
 


 
    
def compute_nu(u_noise_s,v_noise_s,dx,dy,dt):
    du_dx = (u_noise_s[2:, 1:-1] - u_noise_s[:-2, 1:-1]) / (2 * dx)  # Différences centrées en x
    du_dy = (u_noise_s[1:-1, 2:] - u_noise_s[1:-1, :-2]) / (2 * dy)  # Différences centrées en y
    du_dx = du_dx.unsqueeze(0)  # Ajout d'une dimension pour rendre le tenseur compatible avec pad
    du_dy = du_dy.unsqueeze(0)
     
    # Ajouter des bordures pour aligner les tailles des tenseurs
    diff_u_noise_x = torch.nn.functional.pad(du_dx, (1, 1, 1, 1), mode='replicate')
    diff_u_noise_y= torch.nn.functional.pad(du_dy, (1, 1, 1, 1), mode='replicate')
    
    dv_dx = (v_noise_s[2:, 1:-1] - v_noise_s[:-2, 1:-1]) / (2 * dx)  # Différences centrées en x
    dv_dy = (v_noise_s[1:-1, 2:] - v_noise_s[1:-1, :-2]) / (2 * dy)  # Différences centrées en y
    dv_dx = dv_dx.unsqueeze(0)  # Ajout d'une dimension pour rendre le tenseur compatible avec pad
    dv_dy = dv_dy.unsqueeze(0)
    
    # Ajouter des bordures pour aligner les tailles des tenseurs
    diff_v_noise_x = torch.nn.functional.pad(dv_dx, (1, 1, 1, 1), mode='replicate')
    diff_v_noise_y= torch.nn.functional.pad(dv_dy, (1, 1, 1, 1), mode='replicate') 
    
    grad_mean = torch.mean(diff_u_noise_x**2+diff_u_noise_y**2 + diff_v_noise_x**2+diff_v_noise_y**2)
    # gamma_0 = (1 / (8 * dt)) * grad_mean
    gamma_0 = (grad_mean/ 8 )* dt
    
    # print("gamma_0",gamma_0)
    nu=(dx**2) *gamma_0
    print("nu",nu)
    return nu
    
    
# def grad_x_y(u_noise_s,dx,dy):plot_spec_sdbt_psi()
#     N=u_noise_s.shape[0] 
#     M=u_noise_s.shape [0]
#     # print(M,N) 
#     diff_x =torch.zeros((M,N))
#     diff_y =torch.zeros((M,N))
#     for j in range(M ):
#         for i in range(N ):
#             if j==0: 
#                 if  i==0:
#                     # aa=x[i+1]-x[i]
#                     # print(aa)
#                     a=(u_noise_s[j ,i+1]-u_noise_s[j ,i])/dx
#                     b=(u_noise_s[j+1 ,i ]-u_noise_s[j ,i])/dy
#                     diff_x[j ,i]=a# -b 
#                     diff_y[j ,i]=b 
#                 elif i==N-1:
#                     a=(u_noise_s[j ,i]-u_noise_s[j  ,i-1 ])/dx
#                     b=(u_noise_s[j+1 ,i ]-u_noise_s[j ,i])/dy
#                     diff_x[j ,i]=a #-b 
#                     diff_y[j ,i]=b
#                 else:
#                     # aa=y[j+1]-y[j]
#                     # print(aa)
#                     a=(u_noise_s[j ,i+1]-u_noise_s[j  ,i-1 ])/(2*dx)
#                     b=(u_noise_s[j+1 ,i ]-u_noise_s[j ,i])/dy
#                     diff_x[j ,i]=a#-b 
#                     diff_y[j ,i]=b
#             elif j==M-1: 
#                 if   i==0:
#                     a=(u_noise_s[j ,i+1]-u_noise_s[j ,i])/dx
#                     b=(u_noise_s[j ,i]-u_noise_s[j -1 ,i])/dy
#                     diff_x[j ,i]=a #-b 
#                     diff_y[j ,i]=b
#                 elif  i==N-1:
#                     a=(u_noise_s[j ,i]-u_noise_s[j  ,i-1 ])/dx
#                     b=(u_noise_s[j ,i]-u_noise_s[j -1 ,i])/dy
#                     diff_x[j ,i]=a #-b 
#                     diff_y[j ,i]=b
#                 else:
#                     a=(u_noise_s[j ,i+1]-u_noise_s[j  ,i-1 ])/(2*dx)
#                     b=(u_noise_s[j ,i]-u_noise_s[j -1 ,i])/dy
#                     diff_x[j ,i]=a #-b 
#                     diff_y[j ,i]=b
#             else:        
#                 if  i==0:
#                     a=(u_noise_s[j ,i+1]-u_noise_s[j ,i])/dx
#                     b=(u_noise_s[j+1 ,i ]-u_noise_s[j -1 ,i])/(2*dy)
#                     diff_x[j ,i]=a#-b 
#                     diff_y[j ,i]=b
#                     #print(a,b)
#                 elif i==N-1:
#                     a=(u_noise_s[j ,i]-u_noise_s[j  ,i-1 ])/dx
#                     b=(u_noise_s[j+1 ,i ]-u_noise_s[j -1 ,i])/(2*dy)
#                     diff_x[j ,i]=a #-b 
#                     diff_y[j ,i]=b
#                 else: 
#                     a=(u_noise_s[j ,i+1]-u_noise_s[j  ,i-1 ])/(2*dx)
#                     b=(u_noise_s[j+1 ,i ]-u_noise_s[j -1 ,i])/(2*dy)
#                     diff_x[j ,i]=a# -b  
#                     diff_y[j ,i]=b
#     # print("diff_x", diff_x.size() ) 
#     # print("diff_y", diff_y.size() ) 
#     return diff_x, diff_y
if __name__ == "__main__":  
    plot_spec_sdbt_psi()
    # compute_gamma()