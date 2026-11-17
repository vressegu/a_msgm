#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jan 31 16:35:31 2025

@author: acta
"""



from compute_spectrum import PSD 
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
    if q_over_f0.shape[1]==1:
        psd = PSD(param,q_over_f0[0][0],q_over_f0[0][0])
        noise_image = psd.ke_spec_u(q_over_f0[0][0]   )/2   
        or_image = psd.ke_spec_u(q_0[0][0]  )/2 
        #print("ke_s",or_image)
        
        
        ke_spec_uv = psd.ke_spec0(torch.cat((u_noise,u_noise[:,0:1]),dim=1), torch.cat((v_noise,v_noise[0:1,:]),dim=0))/2 
        #print("ke_s",ke_spec_uv.dtype)
        #print("noise_image.",noise_image)

        # equal = torch.allclose(torch.from_numpy(noise_image), torch.from_numpy(or_image), atol=0.000001)
        # print("Les tenseurs q_t, Approx_J,sont égaux à 2 décimales près :", equal)
        plt.figure( )
        
        plt.loglog(psd.kr, noise_image ,  label='noising image  ' )
        plt.loglog(psd.kr, or_image ,color='green',  label='original image ' )
        plt.loglog(psd.kr, ke_spec_uv ,color='red',  label='sigma dbt /dt   ' )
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
        
        plt.loglog(psd.kr, noise_image ,  label='noising image  ' )
        plt.loglog(psd.kr, or_image ,color='green',  label='original image ' )
        plt.loglog(psd.kr, ke_spec_uv ,color='red',  label='sigma dbt /dt   ' )
        plt.loglog(psd.kr, psd.kr**(-5/3), 'k--', label='-5/3')

        
        plt.title(f'kinetic energy spectra at  {n} step  ')
        plt.xlabel('Isotropic wavenumber')
        plt.ylabel('Power spectral density')
        plt.grid(which='both', axis='both')
        plt.legend()
        #plt.show( )
        plt.savefig(chemin_new_dossier_plt+ f' spectra at  {n} step.png', dpi=300)
        plt.close()


 
def plot_spec_image_uvnoise(advec_F_sto,forcage,q_over_f0,q_0,q_over_f00,q_00,u_noise,v_noise,dx,dy,n,chemin_new_dossier_plt,alpha,add_diss):
 
    param = {
        'dx': dx, # Grid spacing in x-axis
        'dy': dy, # Grid spacing in y-axis
    }
    if q_over_f0.shape[1]==1 and q_over_f0.shape[0]==1:
        psd = PSD(param,q_over_f00[0][0],q_over_f00[0][0])
        noise_image = psd.ke_spec_u(q_over_f00[0][0]   )/2   
        or_image = psd.ke_spec_u(q_00[0][0]  )/2  
        
        ke_spec_uv = psd.ke_spec0(torch.cat((u_noise,u_noise[:,0:1]),dim=1), torch.cat((v_noise,v_noise[0:1,:]),dim=0))/2 

        ke_spec00=psd.kr**(-5/3)
        # noise_image=(ke_spec00[1]/noise_image[1])*noise_image 
        ke_spec00=(or_image[1]/ke_spec00[1])*ke_spec00 
        # or_image=(noise_image[1]/or_image[1])*or_image 
        ke_spec_uv=(ke_spec00 [1]/ke_spec_uv[1])*ke_spec_uv 

        noise_image=(ke_spec_uv[1]/noise_image[1])*noise_image 



        plt.figure( )
        plt.subplot(2, 2, 1)
        # plt.xlim(5e2, 3e4)      # exemple pour spectre
        # plt.ylim(1e-5, 1e-1) 
        plt.loglog(psd.kr, noise_image ,  label='noising image  ' )
        plt.loglog(psd.kr, or_image ,color='green',  label='original image ' )
        plt.loglog(psd.kr, ke_spec_uv ,color='red',  label='sigma dbt /dt   ' )
        plt.loglog(psd.kr, ke_spec00, 'k--', label='-5/3')
        # plt.title(f'kinetic energy spectra at  {n} step  ')
        plt.xlabel(rf'$k$')
        plt.ylabel(rf'$E(k)$')
        # plt.grid(which='both', axis='both')
        plt.grid(True, which="both", ls="--", lw=0.5, color="gray", alpha=0.5)
        # plt.grid(False)

        plt.legend(fontsize=4, loc='best', frameon=True, ncol=1)
        #plt.show( )
        plt.subplot(2, 2, 2)
        # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
        plt.imshow(q_over_f0[0][0].cpu().numpy(),   origin="upper", aspect='equal' ,vmin=-100, vmax=-20)
        # plt.imshow(q_over_f0[0][0].cpu().numpy(),   origin="upper", aspect='equal',vmin=-60, vmax=-10)
        # plt.imshow(q_over_f0[0][0].cpu().numpy(), vmin=-0.5, vmax=0.5, origin="upper", aspect='equal')
        # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
        # plt.title(f' img {n} step  ')
        plt.colorbar(fraction=0.046, pad=0.02)

        plt.suptitle(f"Kinetic energy spectra and image at step {n}, noise slope {2-alpha}, add dissip {add_diss}, forcage {forcage} ,advec_F_sto{advec_F_sto}", fontsize=8)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(chemin_new_dossier_plt+ f' spectra +img f {forcage} sto {advec_F_sto}  at  {n} step.png', dpi=300)


        plt.subplot(2, 2, 3)
        # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
        plt.imshow(torch.cat((u_noise,u_noise[:,0:1]),dim=1).cpu().numpy(),  origin="upper", aspect='equal')
        # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
        plt.title(f' u_noise  ')
        plt.colorbar(fraction=0.046, pad=0.02)

        plt.subplot(2, 2, 4)
        # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
        plt.imshow(torch.cat((v_noise,v_noise[0:1,:]),dim=0).cpu().numpy(),   origin="upper", aspect='equal')
        # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
        plt.title(f' v_noise  ')
        plt.colorbar(fraction=0.046, pad=0.02)

        plt.suptitle(f"Kinetic energy spectra and image at step {n}, noise slope {2-alpha}, add dissip {add_diss}, forcage {forcage} ,advec_F_sto{advec_F_sto}", fontsize=8)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(chemin_new_dossier_plt+ f' spectra +img f {forcage} sto {advec_F_sto}  at  {n} step.png', dpi=300)
        
        plt.close()
    elif len(q_over_f0.shape)==4:
        psd = PSD(param,q_over_f00[0][0],q_over_f00[0][0])
        noise_image = psd.ke_spec_u(q_over_f00[0][0]   )/2   
        or_image = psd.ke_spec_u(q_00[0][0]  )/2  
        
        ke_spec_uv = psd.ke_spec0(torch.cat((u_noise,u_noise[:,:,:,0:1]),dim=3)[0], torch.cat((v_noise,v_noise[:,:,0:1,:]),dim=2)[0])/2 

        ke_spec00=psd.kr**(-5/3)
        # noise_image=(ke_spec00[1]/noise_image[1])*noise_image 
        ke_spec00=(or_image[1]/ke_spec00[1])*ke_spec00 
        # or_image=(noise_image[1]/or_image[1])*or_image 
        ke_spec_uv=(ke_spec00 [1]/ke_spec_uv[1])*ke_spec_uv 

        noise_image=(ke_spec_uv[1]/noise_image[1])*noise_image 



        plt.figure( )
        plt.subplot(2, 2, 1)
        if alpha==-5/3:
            plt.xlim(2e1, 2e3)      # exemple pour spectre
            plt.ylim(5e-4, 1e3) 
        else:
            plt.xlim(1e2, 1e5)      # exemple pour spectre
            plt.ylim(1e-5, 1e3) 
        plt.loglog(psd.kr, noise_image ,  label='noising image  ' )
        plt.loglog(psd.kr, or_image ,color='green',  label='original image ' )
        plt.loglog(psd.kr, ke_spec_uv ,color='red',  label='sigma dbt /dt   ' )
        plt.loglog(psd.kr, ke_spec00, 'k--', label='-5/3')
        # plt.title(f'kinetic energy spectra at  {n} step  ')
        plt.xlabel(rf'$k$')
        plt.ylabel(rf'$E(k)$')
        # plt.grid(which='both', axis='both')
        plt.grid(True, which="both", ls="--", lw=0.5, color="gray", alpha=0.5)
        # plt.grid(False)

        plt.legend(fontsize=4, loc='best', frameon=True, ncol=1)
        #plt.show( )
        plt.subplot(2, 2, 2)
        # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
        plt.imshow(q_over_f0[0][0].cpu().numpy(),   origin="upper", aspect='equal',vmin=-125, vmax=-25)
        # plt.imshow(q_over_f0[0][0].cpu().numpy(), vmin=-0.5, vmax=0.5, origin="upper", aspect='equal')
        # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
        # plt.title(f' img {n} step  ')
        plt.colorbar(fraction=0.046, pad=0.02)

        plt.suptitle(f"Kinetic energy spectra and image at step {n}, noise slope {2-alpha}, add dissip {add_diss}, forcage {forcage} ,advec_F_sto{advec_F_sto}", fontsize=8)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(chemin_new_dossier_plt+ f' spectra +img f {forcage} sto {advec_F_sto}  at  {n} step.png', dpi=300)


        plt.subplot(2, 2, 3)
        # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
        plt.imshow(torch.cat((u_noise,u_noise[:,:,:,0:1]),dim=3)[0].squeeze().cpu().numpy(),  origin="upper", aspect='equal')
        # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
        plt.title(f' u_noise  ')
        plt.colorbar(fraction=0.046, pad=0.02)

        plt.subplot(2, 2, 4)
        # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
        plt.imshow(torch.cat((v_noise,v_noise[:,:,0:1,:]),dim=2)[0].squeeze().cpu().numpy(),   origin="upper", aspect='equal')
        # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
        plt.title(f' v_noise  ')
        plt.colorbar(fraction=0.046, pad=0.02)

        plt.suptitle(f"Kinetic energy spectra and image at step {n}, noise slope {2-alpha}, add dissip {add_diss}, forcage {forcage} ,advec_F_sto{advec_F_sto}", fontsize=8)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(chemin_new_dossier_plt+ f' spectra +img f {forcage} sto {advec_F_sto}  at  {n} step.png', dpi=300)
        
        plt.close()
    else:
        psd = PSD(param,q_over_f0[0][0] ,q_over_f0[0][1] )
        noise_image = psd.ke_spec0(q_over_f0[0][0] ,q_over_f0[0][1] )/2   
        or_image = psd.ke_spec0(q_0[0][0] ,q_0[0][1] )/2   
        ke_spec_uv = psd.ke_spec0(torch.cat((u_noise,u_noise[:,0:1]),dim=1), torch.cat((v_noise,v_noise[0:1,:]),dim=0))/2 
        
        plt.figure( )
        
        plt.loglog(psd.kr, noise_image ,  label='noising image  ' )
        plt.loglog(psd.kr, or_image ,color='green',  label='original image ' )
        plt.loglog(psd.kr, ke_spec_uv ,color='red',  label='sigma dbt /dt   ' )
        plt.loglog(psd.kr, psd.kr**(-5/3), 'k--', label='-5/3')

        
        plt.title(f'kinetic energy spectra at  {n} step  ')
        plt.xlabel(rf'$k$')
        plt.ylabel(rf'$E(k)$')
        plt.grid(which='both', axis='both')
        plt.legend()
        #plt.show( )
        plt.savefig(chemin_new_dossier_plt+ f' spectra at  {n} step.png', dpi=300)
        plt.close()

        
        # np.save(self.folder_U + filename, self.q_over_f0[0][0].cpu().numpy()) 
        # plt.imsave(self.folder_U + filename+'.jpg', self.q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3)




def plot_spec_image(advec_F_sto,forcage,q_over_f0,q_0,q_over_f00,q_00,u_noise,v_noise,dx,dy,n,chemin_new_dossier_plt,alpha,add_diss,normalize_data_type):
 
    param = {
        'dx': dx, # Grid spacing in x-axis
        'dy': dy, # Grid spacing in y-axis
    }
    if q_over_f0.shape[1]==1 and q_over_f0.shape[0]==1:
            psd = PSD(param,q_over_f00[0][0],q_over_f00[0][0])
            noise_image = psd.ke_spec_u(q_over_f00[0][0]   )/2   
            or_image = psd.ke_spec_u(q_00[0][0]  )/2  
            
            ke_spec_uv = psd.ke_spec0(torch.cat((u_noise,u_noise[:,0:1]),dim=1), torch.cat((v_noise,v_noise[0:1,:]),dim=0))/2 

            ke_spec00=psd.kr**(-5/3)
            ke_spec1=psd.kr**(1)
            # noise_image=(ke_spec00[1]/noise_image[1])*noise_image 
            ke_spec00=(or_image[1]/ke_spec00[1])*ke_spec00 
            # or_image=(noise_image[1]/or_image[1])*or_image 
            ke_spec_uv=(ke_spec00 [1]/ke_spec_uv[1])*ke_spec_uv 

            noise_image=(ke_spec_uv[1]/noise_image[1])*noise_image 
            ke_spec1=(noise_image[1]/ke_spec1[1])*ke_spec1 



            if n==0:
                plt.figure( )
                plt.subplot(1, 2, 1)  
                # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
                plt.imshow(torch.cat((u_noise,u_noise[:,0:1]),dim=1).cpu().numpy(),  origin="upper", aspect='equal')
                # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
                plt.title(f' u_noise  ')
                plt.colorbar(fraction=0.046, pad=0.02)

                plt.subplot(1, 2, 2)
                # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
                plt.imshow(torch.cat((v_noise,v_noise[0:1,:]),dim=0).cpu().numpy(),   origin="upper", aspect='equal')
                # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
                plt.title(f' v_noise  ')
                plt.colorbar(fraction=0.046, pad=0.02)
                plt.suptitle(f"  noise slope {2-alpha} ", fontsize=8)
                plt.tight_layout(rect=[0, 0, 1, 0.95])
                plt.savefig(chemin_new_dossier_plt+ f'  wavelet_noise.png', dpi=300)


            plt.figure( )
            plt.subplot(1, 2, 1)
            # if normalize_data_type=="center_only":
            #     plt.xlim(5e2, 5e4)      # exemple pour spectre
            #     plt.ylim(1e-5, 1e0) 
            # elif normalize_data_type=="centerer_spmean":
            #     plt.xlim(5e2, 5e4)      # exemple pour spectre
            #     plt.ylim(1e-5, 1e0) 
            # elif normalize_data_type=="centerer_spmean_stdgl":
            #     plt.xlim(5e2, 5e4)      # exemple pour spectre
            #     plt.ylim(1e-9, 1e-2) 
            # elif normalize_data_type=="cent_pxw":
            #         plt.xlim(5e2, 5e4)      # exemple pour spectre
            #         plt.ylim(1e-7, 1e0)

            plt.loglog(psd.kr, noise_image ,  label='noising image  ' )
            plt.loglog(psd.kr, or_image ,color='green',  label='original image ' )
            plt.loglog(psd.kr, ke_spec_uv ,color='red',  label='sigma dbt /dt   ' )
            plt.loglog(psd.kr, ke_spec00, 'k--', label='-5/3')
            plt.loglog(psd.kr, ke_spec1, 'k--', label='1')
            # plt.title(f'kinetic energy spectra at  {n} step  ')
            plt.xlabel(rf'$k$')
            plt.ylabel(rf'$E(k)$')
            # plt.grid(which='both', axis='both')
            plt.grid(True, which="both", ls="--", lw=0.5, color="gray", alpha=0.5)
            # plt.grid(False)

            plt.legend(fontsize=4, loc='best', frameon=True, ncol=1)
            #plt.show( )
            plt.subplot(1, 2, 2)
            # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
            vmin=None
            vmax=None
            # if normalize_data_type=="center_only":
            #     vmin=-6 
            #     vmax=20
            # elif normalize_data_type=="centerer_spmean":
            #     vmin=-120
            #     vmax=-40
            # elif normalize_data_type=="centerer_spmean_stdgl":
            #     vmin=-3
            #     vmax=3
            # elif normalize_data_type=="cent_pxw":
            #     vmin=-3
            #     vmax=3
            # print(f"Image values: vmax={vmax}")
            plt.imshow(q_over_f0[0][0].cpu().numpy(),   origin="upper", aspect='equal' ,vmin=vmin, vmax=vmax)
            # plt.imshow(q_over_f0[0][0].cpu().numpy(),   origin="upper", aspect='equal',vmin=-60, vmax=-10)
            # plt.imshow(q_over_f0[0][0].cpu().numpy(), vmin=-0.5, vmax=0.5, origin="upper", aspect='equal')
            # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
            # plt.title(f' img {n} step  ')
            plt.colorbar(fraction=0.046, pad=0.02)

            plt.suptitle(f"Kinetic energy spectra and image at step {n}, noise slope {2-alpha}, \n add dissip {add_diss}, forcage {forcage} ,advec_F_sto { advec_F_sto},\n normalized {normalize_data_type}", fontsize=8)
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            plt.savefig(chemin_new_dossier_plt+ f' spectra +img f {forcage} sto {advec_F_sto}  at  {n} step.png', dpi=300)

            plt.close()
    elif len(q_over_f0.shape)==4:
        psd = PSD(param,q_over_f00[0][0],q_over_f00[0][0])
        noise_image = psd.ke_spec_u(q_over_f00[0][0]   )/2   
        or_image = psd.ke_spec_u(q_00[0][0]  )/2  
        
        ke_spec_uv = psd.ke_spec0(torch.cat((u_noise,u_noise[:,:,:,0:1]),dim=3)[0], torch.cat((v_noise,v_noise[:,:,0:1,:]),dim=2)[0])/2 

        ke_spec00=psd.kr**(-5/3)
        ke_spec1=psd.kr**(1)
        # noise_image=(ke_spec00[1]/noise_image[1])*noise_image 

        ke_spec00=(or_image[1]/ke_spec00[1])*ke_spec00  
        # or_image=(noise_image[1]/or_image[1])*or_image 
        ke_spec_uv=(ke_spec00 [1]/ke_spec_uv[1])*ke_spec_uv 

        noise_image=(ke_spec_uv[1]/noise_image[1])*noise_image 
        ke_spec1=(noise_image[1]/ke_spec1[1])*ke_spec1 
        if n==0:
                plt.figure( )
                plt.subplot(1, 2, 1)  
                # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
                plt.imshow(torch.cat((u_noise,u_noise[:,:,:,0:1]),dim=3)[0].squeeze().cpu().numpy(),  origin="upper", aspect='equal')
                # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
                plt.title(f' u_noise  ')
                plt.colorbar(fraction=0.046, pad=0.02)

                plt.subplot(1, 2, 2)
                # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
                plt.imshow(torch.cat((v_noise,v_noise[:,:,0:1,:]),dim=2)[0].squeeze().cpu().numpy(),   origin="upper", aspect='equal')
                # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
                plt.title(f' v_noise  ')
                plt.colorbar(fraction=0.046, pad=0.02)
                plt.suptitle(f"  noise slope {2-alpha} ", fontsize=8)
                plt.tight_layout(rect=[0, 0, 1, 0.95])
                plt.savefig(chemin_new_dossier_plt+ f'  wavelet_noise.png', dpi=300)


        plt.figure( )
        plt.subplot(1, 2, 1)
        if normalize_data_type=="center_only":
            plt.xlim(5e2, 5e4)      # exemple pour spectre
            plt.ylim(1e-5, 1e0) 
        elif normalize_data_type=="centerer_spmean":
            plt.xlim(5e2, 5e4)      # exemple pour spectre
            plt.ylim(1e-8, 1e-2) 
        elif normalize_data_type=="centerer_spmean_stdgl":
            plt.xlim(5e2, 5e4)      # exemple pour spectre
            plt.ylim(1e-9, 1e-2) 
        elif normalize_data_type=="cent_pxw":
                plt.xlim(5e2, 5e4)      # exemple pour spectre
                plt.ylim(1e-7, 1e0)

        plt.loglog(psd.kr, noise_image ,  label='noising image  ' )
        plt.loglog(psd.kr, or_image ,color='green',  label='original image ' )
        plt.loglog(psd.kr, ke_spec_uv ,color='red',  label='sigma dbt /dt   ' )
        plt.loglog(psd.kr, ke_spec00, 'k--', label='-5/3')
        plt.loglog(psd.kr, ke_spec1, 'k--', label='1')
        # plt.title(f'kinetic energy spectra at  {n} step  ')
        plt.xlabel(rf'$k$')
        plt.ylabel(rf'$E(k)$')
        # plt.grid(which='both', axis='both')
        # plt.grid(True, which="both", ls="--", lw=0.5, color="gray", alpha=0.5)
        plt.grid(False)

        plt.legend(fontsize=4, loc='best', frameon=True, ncol=1)
        #plt.show( )
        plt.subplot(1, 2, 2)
        # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
        vmin=None
        vmax=None
        if normalize_data_type=="center_only":
            #  pass
            vmin=-3
            vmax=3
        elif normalize_data_type=="centerer_spmean":
            vmin=-3
            vmax=3
        elif normalize_data_type=="centerer_spmean_stdgl":
            vmin=-3
            vmax=3
        elif normalize_data_type=="cent_pxw":
            vmin=-3
            vmax=3
        # print(f"Image values: vmax={vmax}")
        plt.imshow(q_over_f0[0][0].cpu().numpy(),   origin="upper", aspect='equal' ,vmin=vmin, vmax=vmax)
        plt.axis('off')

        plt.colorbar(fraction=0.046, pad=0.02)

        plt.suptitle(f"Kinetic energy spectra and image at step {n}, noise slope {2-alpha}, \n add dissip {add_diss}, forcage {forcage} ,advec_F_sto { advec_F_sto},\n normalized {normalize_data_type}", fontsize=8)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(chemin_new_dossier_plt+ f' spectra +img f {forcage} sto {advec_F_sto}  at  {n} step.png', dpi=300)

        plt.close()
    

        # psd = PSD(param,q_over_f00[0][0],q_over_f00[0][0])
        # noise_image = psd.ke_spec_u(q_over_f00[0][0]   )/2   
        # or_image = psd.ke_spec_u(q_00[0][0]  )/2  
        
        # ke_spec_uv = psd.ke_spec0(torch.cat((u_noise,u_noise[:,:,:,0:1]),dim=3)[0], torch.cat((v_noise,v_noise[:,:,0:1,:]),dim=2)[0])/2 

        # ke_spec00=psd.kr**(-5/3)
        # # noise_image=(ke_spec00[1]/noise_image[1])*noise_image 
        # ke_spec00=(or_image[1]/ke_spec00[1])*ke_spec00 
        # # or_image=(noise_image[1]/or_image[1])*or_image 
        # ke_spec_uv=(ke_spec00 [1]/ke_spec_uv[1])*ke_spec_uv 

        # noise_image=(ke_spec_uv[1]/noise_image[1])*noise_image 



        # plt.figure( )
        # plt.subplot(2, 2, 1)
        # if alpha==-5/3:
        #     plt.xlim(2e1, 2e3)      # exemple pour spectre
        #     plt.ylim(5e-4, 1e3) 
        # else:
        #     plt.xlim(1e2, 1e5)      # exemple pour spectre
        #     plt.ylim(1e-5, 1e3) 
        # plt.loglog(psd.kr, noise_image ,  label='noising image  ' )
        # plt.loglog(psd.kr, or_image ,color='green',  label='original image ' )
        # plt.loglog(psd.kr, ke_spec_uv ,color='red',  label='sigma dbt /dt   ' )
        # plt.loglog(psd.kr, ke_spec00, 'k--', label='-5/3')
        # # plt.title(f'kinetic energy spectra at  {n} step  ')
        # plt.xlabel('Isotropic wavenumber')
        # plt.ylabel('Power spectral density')
        # # plt.grid(which='both', axis='both')
        # plt.grid(True, which="both", ls="--", lw=0.5, color="gray", alpha=0.5)
        # # plt.grid(False)

        # plt.legend(fontsize=4, loc='best', frameon=True, ncol=1)
        # #plt.show( )
        # plt.subplot(2, 2, 2)
        # # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
        # if normalize_data_type=="center_only":
        #         vmin=-50
        #         vmax=50
        # elif normalize_data_type=="centerer_spmean":
        #         vmin=-120
        #         vmax=-40
        # elif normalize_data_type=="centerer_spmean_stdgl":
        #         vmin=-3
        #         vmax=3
        # elif normalize_data_type=="cent_pxw":
        #         vmin=-3
        #         vmax=3
        # # print(f"Image values: vmin={vmin}")

        # plt.imshow(q_over_f0[0][0].cpu().numpy(),   origin="upper", aspect='equal',vmin=vmin, vmax=vmax)
        # # plt.imshow(q_over_f0[0][0].cpu().numpy(),   origin="upper", aspect='equal',vmin=vmin, vmax=vmax)
        # # plt.imshow(q_over_f0[0][0].cpu().numpy(), vmin=-0.5, vmax=0.5, origin="upper", aspect='equal')
        # # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
        # # plt.title(f' img {n} step  ')
        # plt.colorbar(fraction=0.046, pad=0.02)

        # plt.suptitle(f"Kinetic energy spectra and image at step {n}, noise slope {2-alpha}, add dissip {add_diss}, forcage {forcage} ,advec_F_sto{advec_F_sto}", fontsize=8)
        # plt.tight_layout(rect=[0, 0, 1, 0.95])
        # plt.savefig(chemin_new_dossier_plt+ f' spectra +img f {forcage} sto {advec_F_sto}  at  {n} step.png', dpi=300)


        # plt.subplot(2, 2, 3)
        # # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
        # plt.imshow(torch.cat((u_noise,u_noise[:,:,:,0:1]),dim=3)[0].squeeze().cpu().numpy(),  origin="upper", aspect='equal')
        # # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
        # plt.title(f' u_noise  ')
        # plt.colorbar(fraction=0.046, pad=0.02)

        # plt.subplot(2, 2, 4)
        # # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
        # plt.imshow(torch.cat((v_noise,v_noise[:,:,0:1,:]),dim=2)[0].squeeze().cpu().numpy(),   origin="upper", aspect='equal')
        # # plt.imshow( q_over_f0[0][0].cpu().numpy(),vmin=-3, vmax=3, origin="upper")
        # plt.title(f' v_noise  ')
        # plt.colorbar(fraction=0.046, pad=0.02)

        # plt.suptitle(f"Kinetic energy spectra and image at step {n}, noise slope {2-alpha}, add dissip {add_diss}, forcage {forcage} ,advec_F_sto{advec_F_sto}", fontsize=8)
        # plt.tight_layout(rect=[0, 0, 1, 0.95])
        # plt.savefig(chemin_new_dossier_plt+ f' spectra +img f {forcage} sto {advec_F_sto}  at  {n} step.png', dpi=300)
        
        # plt.close()
 