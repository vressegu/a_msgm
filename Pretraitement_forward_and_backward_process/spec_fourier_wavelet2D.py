#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 12 16:43:10 2024

@author: mctallamakou
"""

from pytorch_wavelets import DWTForward, DWTInverse
import numpy as np
from Get_device import get_device
from compute_spectrum import PSD
import matplotlib.pyplot as plt
# plt.rcParams['text.usetex'] = False
# plt.rcParams['font.family'] = 'sans-serif'
# plt.rcParams['font.sans-serif'] = ['Arial']

# plt.ion()
import torch
import pywt  # PyWavelets pour les ondelettes


 
def spectrum_w_2d(u, J,dx,dy,device):
    # Kj = [(2*torch.pi)/2**i for i in range(1,j+1)]  
    # Kj = torch.tensor(Kj, device=device)
     
    # Kj=torch.minimum(Kj/dx, Kj/dy ) 
    if not isinstance(u, torch.Tensor):
        raise TypeError("Le signal d'entrée 'u' doit être un torch.Tensor.")

    
    dwt = DWTForward(J, wave='db4', mode='periodization').to(device) 
    coeffs = dwt(u)
     
      
     
    KJ = torch.zeros(J)  # Crée KJ directement sur le GPU ou CPU
    ewc = torch.zeros(J, device=device)  # Pareil pour ewc
    for i in range(J):  
        ai= 2**(i+1) 
        kJ = (2*torch.pi)/ai 
        # KJ = KJ.to(device)
        kJ = torch.tensor(kJ, device=device)
        kJ =torch.minimum(kJ /dx, kJ /dy ) 
        c_i =  coeffs[1][i]    
        print('c_i', c_i.size(), i)
        # energy = 0.5 * torch.sum(c_i**2) /(2**( i+1))
        print(2**( J-1-i))
        energy = 0.5 * torch.sum(c_i**2) /(2**( J-1-i))**2
        #energy =   torch.sum(c_i**2) /(3*(2**( J-1-i))**2)

        # Normalisation
        normalization = (
            torch.sqrt(torch.tensor(2**(i+1) * 2 **
                       ((i+1) + 1), dtype=torch.float32))
            - torch.sqrt(torch.tensor(2**(i+1) * 2 **
                         ((i+1) - 1), dtype=torch.float32))
        )

        ewc[i] = energy  #/ normalization
        KJ[i]=kJ 
    
    ewc = torch.flip(ewc, dims=[0])
    KJ = torch.flip(KJ, dims=[0])
    return KJ, ewc

def spectrum_w_2d0(u, J,dx,dy):
    # Kj = [(2*np.pi)/2**i for i in range(1,j+1)]
    # Kj = np.array(Kj)
    # Kj=np.minimum(Kj/dx, Kj/dy ) 
    if not isinstance(u, torch.Tensor):
        raise TypeError("Le signal d'entrée 'u' doit être un torch.Tensor.")

    u_np = u.numpy()
    coeffs = pywt.wavedec2(u_np, 'db4', level=J, mode='periodization')
    # print('u_np', u_np.shape)

    ewc = torch.zeros(J)
    KJ = torch.zeros(J)
    for i in range(J):
        ai= 2**(J-i) 
        kJ = (2*np.pi)/ai  
        kJ=np.minimum(kJ/dx, kJ/dy )
        
        c_i = torch.tensor(np.array(coeffs[i+1])) 
        # print(c_i.size())
        
        energy = 0.5 * torch.sum(c_i**2) /(2**(i))**2

        # Normalisation
        normalization = (
            torch.sqrt(torch.tensor(2**(i+1) * 2 **
                       ((i+1) + 1), dtype=torch.float32))
            - torch.sqrt(torch.tensor(2**(i+1) * 2 **
                         ((i+1) - 1), dtype=torch.float32))
        )

        ewc[i] = energy  #/ normalization
        KJ[i]=kJ

    return KJ,ewc

def test_spec():
    device = get_device(gpu_index=0)
    # print(f"Utilisation de l'appareil: {device}")
    arr_kwargs = {'dtype':torch.float64, 'device': device}
    J = 8  # Remplacez par la valeur de j souhaitée
    ss = -(5/3) # (5/3)  # Exposant utilisé dans ke^(ss)

    u = torch.randn(1,1,2**J, 2**J).to(device)
    uf_noise = torch.fft.fft2(u)

#     # Création de ke
    ke = (2 * torch.pi) * \
        torch.cat([torch.arange(0, 2**J // 2 + 1),
                  torch.arange(-2**J // 2 + 1, 0)])
        
    freqs_x, freqs_y = torch.meshgrid(ke, ke, indexing="ij")
    
    kh = np.sqrt(freqs_x**2 + freqs_y**2)
    plt.figure()
    plt.imshow(kh.numpy(), cmap="viridis" )
    plt.colorbar(label=" ")
    plt.title("kh")
    plt.xlabel("Index")
    plt.ylabel("Amplitude")
    

    sp_u = torch.abs(kh)**(ss-1)
    
    sp_u[0,0] = 0
    sp_u[:, 2**J // 2] = 0
    sp_u[2**J // 2, :] = 0

    dx = 1
    dy = 1
    u = torch.real(torch.fft.ifft2(torch.sqrt(sp_u).to(device) * uf_noise))
    print('u', u.shape)
    

    param = {
        'dx': dx,  # Grid spacing in x-axis
        'dy': dy,  # Grid spacing in y-axis
    }
    psd = PSD(param, u.cpu().numpy(), u.cpu().numpy())
    ke_spec00 = psd.ke_spec_u(u.cpu().numpy())/2
    
    dx=1 
    dy=1
    



    # Calcul du spectre d'énergie
    KJ , ewc = spectrum_w_2d(u, J,dx,dy,device)
    
    # ewc = torch.flip(ewc, dims=[0])
    KJ0 , ewc0 = spectrum_w_2d0(u.cpu(), J,dx,dy)
    assert torch.equal(KJ.cpu(), KJ0), "il ya pas égalité"
    
    aaa = psd.kr**ss
   

    

    ewc=(ke_spec00[1]/ewc[1])*ewc
    aaa = (ewc[1].cpu()/aaa[1])*aaa
    ewc0 = (aaa[1]/ewc0[1])*ewc0
    
    plt.figure(figsize=(12, 6))
    plt.subplot(2, 1, 1)
    plt.imshow(u.squeeze(0).squeeze(0).cpu().numpy(), cmap="viridis" )
    plt.colorbar(label="Amplitude")
    plt.title("Signal original")
    plt.xlabel("Index")
    plt.ylabel("Amplitude")

    plt.figure(figsize=(12, 6))
    # Amplitude spectrale(2**(j + 1))
    # plt.subplot(2, 1, 2)
    plt.loglog(psd.kr, ke_spec00, marker='+', color='blue', label=' fourier 2D'   )
    #plt.loglog(kh.numpy(), fft_result.numpy(), marker='+', label="Spectre de Fourier")
    plt.loglog(psd.kr, aaa, marker='+', label=f'Spectre {-1*ss}')
    plt.loglog(KJ.cpu().numpy(), ewc.cpu().numpy(), marker='o', label=" ondelette_torch")
    plt.loglog(KJ0.numpy(), ewc0.numpy(), marker='o', label=" ondelette_np")
    plt.title("Transformée de Fourier")
    plt.xlabel("Fréquence")
    plt.ylabel("Amplitude")

    # Adjust legend location manually to avoid performance issues
    # Replace "upper right" with your preferred position
    plt.legend(loc="upper right")

    plt.tight_layout()  # Adjust layout to prevent overlap
    plt.show()
    
    print("end")

# test_spec()

    

if __name__ == "__main__":
    test_spec()
#     j = 8  # Remplacez par la valeur de j souhaitée
#     ss = -(5/3) # (5/3)  # Exposant utilisé dans ke^(ss)

#     u = torch.randn(2**j, 2**j)
#     uf_noise = torch.fft.fft2(u)

# #     # Création de ke
#     ke = (2 * torch.pi) * \
#         torch.cat([torch.arange(0, 2**j // 2 + 1),
#                   torch.arange(-2**j // 2 + 1, 0)])
        
#     freqs_x, freqs_y = torch.meshgrid(ke, ke, indexing="ij")
    
#     kh = np.sqrt(freqs_x**2 + freqs_y**2)
#     plt.figure()
#     plt.imshow(kh.numpy(), cmap="viridis" )
#     plt.colorbar(label=" ")
#     plt.title("kh")
#     plt.xlabel("Index")
#     plt.ylabel("Amplitude")
    

#     sp_u = torch.abs(kh)**(ss-1)
    
#     sp_u[0,0] = 0
#     sp_u[:, 2**j // 2] = 0
#     sp_u[2**j // 2, :] = 0

#     dx = 1
#     dy = 1
#     u = torch.real(torch.fft.ifft2(torch.sqrt(sp_u) * uf_noise))
#     print('u', u.shape)
    
#     # nx=u_noise.shape[-1]
#     # #print(" nx",nx)
#     # ny=u_noise.shape[-1]
#     param = {
#         'dx': dx,  # Grid spacing in x-axis
#         'dy': dy,  # Grid spacing in y-axis
#     }
#     psd = PSD(param, u, u)
#     ke_spec00 = psd.ke_spec_u(u)/2
    
    
    

#     # Calcul de la Transformée de Fourier
#     fft_result = torch.abs(torch.fft.fft2(u)**2)
#     fft_result = fft_result.flatten()
#     # print('fft_result', fft_result.shape)
#     # print('u maxx', torch.max(u))
#     freqs_x = torch.fft.fftfreq(u.size(0))
#     freqs_y = torch.fft.fftfreq(u.size(0))
#     freqs_x, freqs_y = torch.jmeshgrid(freqs_x, freqs_y, indexing="ij")
#     kh = np.maximum(freqs_x, freqs_y).flatten()
#     # kh = np.sqrt(freqs_x**2 + freqs_y**2).flatten()
#     indices_restant = np.where(kh.numpy() > 0)[0]
#     kh = kh[indices_restant]*(2*np.pi)
#     fft_result = fft_result[indices_restant]
#     fft_result = fft_result / (u.shape[0]*u.shape[0])**2
#     # print('kh fourier', kh)

#     # Calcul du spectre d'énergie
#     Kj ,ewc = spectrum_w_2d0(u, j,dx,dy)
#     # ewc = torch.flip(ewc, dims=[0])
#     # Kj = torch.flip(ewc, dims=[0])
#     # print("Énergie spectrale par niveau :")
#     # print(ewc.dtype)

#     # Kj = [(2*np.pi)/2**i for i in range(1,j+1)]
#     # Kj=[(2*np.pi)/2**i for i in range(j)]
    
#     # print('Kj ondelette', Kj)

#     plt.figure(figsize=(12, 6))

#     ewc=(ke_spec00[1]/ewc[1])*ewc

#     aaa = psd.kr**ss

#     sp_nor = (ewc[1]/aaa[1])*aaa
    

#     plt.subplot(2, 1, 1)
#     plt.imshow(u.numpy(), cmap="viridis" )
#     plt.colorbar(label="Amplitude")
#     plt.title("Signal original")
#     plt.xlabel("Index")
#     plt.ylabel("Amplitude")

#     plt.figure(figsize=(12, 6))
#     # Amplitude spectrale
#     # plt.subplot(2, 1, 2)
#     plt.loglog(psd.kr, ke_spec00, marker='+', color='blue', label=' fourier ')
#     #plt.loglog(kh.numpy(), fft_result.numpy(), marker='+', label="Spectre de Fourier")
#     plt.loglog(psd.kr, sp_nor, marker='+', label=f'Spectre {-1*ss}')
#     plt.loglog(Kj, ewc.numpy(), marker='o', label=" ondelette")
#     plt.title("Transformée de Fourier")
#     plt.xlabel("Fréquence")
#     plt.ylabel("Amplitude")

#     # Adjust legend location manually to avoid performance issues
#     # Replace "upper right" with your preferred position
#     plt.legend(loc="upper right")

#     plt.tight_layout()  # Adjust layout to prevent overlap
#     plt.show()