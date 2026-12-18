#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jan 31 16:35:31 2025

@author: acta
"""



from model.MSPDE.compute_spectrum import PSD 
import torch
import matplotlib.pyplot as plt
# plt.rcParams['text.usetex'] = False
# plt.rcParams['font.family'] = 'sans-serif'
# plt.rcParams['font.sans-serif'] = ['Arial']

# plt.ion()



def plot_spec(q_over_f0,q_0,u_noise,v_noise,dx,dy,n,chemin_new_dossier_plt):
    # equal = torch.allclose( q_over_f0, torch.from_numpy(q_0), atol=0.001)
    # print("Les tenseurs q_over_f0, torch.from_numpy(q_0),sont égaux à 2 décimales près :", equal)

   

    # plt.figure(figsize=(10, 5))  # Taille de la figure

    # # Première sous-figure
    # plt.subplot(1, 2, 1)  # 1 ligne, 2 colonnes, 1ère figure
    # plt.imshow(q_over_f0[0][0], cmap="viridis" ,vmin=-8, vmax=8)
    # plt.colorbar(label=" ")
    # plt.title("q_over_f0")
    # plt.xlabel("Index")
    # plt.ylabel("Amplitude")

    # # Deuxième sous-figure
    # plt.subplot(1, 2, 2)  # 1 ligne, 2 colonnes, 2ème figure
    # plt.imshow(q_0[0][0], cmap="viridis" ,vmin=-8, vmax=8)
    # plt.colorbar(label=" ")
    # plt.title("q_0")
    # plt.xlabel("Index")
    # plt.ylabel("Amplitude")

    # plt.tight_layout()  # Ajuste l'espacement entre les plots
    # plt.show()
    
    
    param = {
        'dx': dx, # Grid spacing in x-axis
        'dy': dy, # Grid spacing in y-axis
    }
    if q_over_f0.shape[1]==1 and len(q_over_f0.shape)==4:

        psd = PSD(param,q_over_f0[0][0],q_over_f0[0][0]  )
        noise_image = psd.ke_spec_u(q_over_f0[0][0]  )/2  
        
        

        or_image = psd.ke_spec_u(q_0[0][0] )/2 
        #print("ke_s",or_image)
        
        
        ke_spec_uv = psd.ke_spec0(torch.cat((u_noise,u_noise[:,0:1]),dim=1), torch.cat((v_noise,v_noise[0:1,:]),dim=0))/2 
        #print("ke_s",ke_spec_uv.dtype)
        #print("noise_image.",noise_image)

        # equal = torch.allclose(torch.from_numpy(noise_image), torch.from_numpy(or_image), atol=0.000001)
        # print("Les tenseurs q_t, Approx_J,sont égaux à 2 décimales près :", equal)
        plt.figure( )
        
        plt.loglog(psd.kr, noise_image , marker='o',label='noising image  ' )
        plt.loglog(psd.kr, or_image ,color='green',marker='*', label='original image ' )
        plt.loglog(psd.kr, ke_spec_uv ,color='red',marker='+', label='sigma dbt /dt   ' )
        plt.loglog(psd.kr, psd.kr**(-5/3), 'k--', label='-5/3')

        
        plt.title(f'kinetic energy spectra at  {n} step  ')
        plt.xlabel('Isotropic wavenumber')
        plt.ylabel('Power spectral density')
        plt.grid(which='both', axis='both')
        plt.legend()
        #plt.show( )
        plt.savefig(chemin_new_dossier_plt+ f' spectra at  {n} step.png', dpi=300)
        plt.close()

    else:
        psd = PSD(param,q_over_f0[0][0] ,q_over_f0[0][1] )
        noise_image = psd.ke_spec0(q_over_f0[0][0] ,q_over_f0[0][1] )/2  
        
        

        or_image = psd.ke_spec0(q_0[0][0] ,q_0[0][1] )/2 
        #print("ke_s",or_image)
        
        
        ke_spec_uv = psd.ke_spec0(torch.cat((u_noise,u_noise[:,0:1]),dim=1), torch.cat((v_noise,v_noise[0:1,:]),dim=0))/2 
        #print("ke_s",ke_spec_uv.dtype)
        #print("noise_image.",noise_image)

        # equal = torch.allclose(torch.from_numpy(noise_image), torch.from_numpy(or_image), atol=0.000001)
        # print("Les tenseurs q_t, Approx_J,sont égaux à 2 décimales près :", equal)
        plt.figure( )
        
        plt.loglog(psd.kr, noise_image , marker='o',label='noising image  ' )
        plt.loglog(psd.kr, or_image ,color='green',marker='*', label='original image ' )
        plt.loglog(psd.kr, ke_spec_uv ,color='red',marker='+', label='sigma dbt /dt   ' )
        plt.loglog(psd.kr, psd.kr**(-5/3), 'k--', label='-5/3')

        
        plt.title(f'kinetic energy spectra at  {n} step  ')
        plt.xlabel('Isotropic wavenumber')
        plt.ylabel('Power spectral density')
        plt.grid(which='both', axis='both')
        plt.legend()
        #plt.show( )
        plt.savefig(chemin_new_dossier_plt+ f' spectra at  {n} step.png', dpi=300)
        plt.close()


 