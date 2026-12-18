import time
from matplotlib import pyplot as plt
import numpy as np
import torch
# from Get_device import get_device


def generate_uniform_on_sphere( shape,device): 
        # Let X_i be N(0,1) and  lambda^2 =2 sum X_i^2, then (X_1,...,X_d) / lambda  is uniform in S^{d-1}
        num_samples=shape
        X = torch.randn(num_samples).to( device)
        X_norm = torch.linalg.norm(X, dim = (2,3)).reshape(num_samples[0],num_samples[1])
        X = X / X_norm.view(num_samples[0],  num_samples[1], 1, 1)
     
        return X


def gen_radial_distribution( num_samples,r_T): 
        U = torch.rand(num_samples)   # uniform 
        r_gen = np.quantile( r_T, U).reshape(num_samples,1)
        validate = False
        if validate:
           
            r_plot = r_gen#.clone() 
            plt.hist(r_plot, bins = 100, alpha = 0.5, density = True)
            time.sleep(0.5)
          
        return r_gen


def latent_sample( num_samples,   device , r_T,shape):
        # init from prior
        r = r_T.reshape(num_samples,1)  
        s =  generate_uniform_on_sphere(shape,device)
        x0 = r.view(num_samples,  shape[1], 1, 1).to(device) * s  
        return x0

def compute_LS_0(data,devices):
     num_samples=data.shape[0]
     r_T = torch.linalg.norm(data.view(num_samples, -1), dim=1 )
     x_latent=latent_sample( num_samples,  devices , r_T,data.shape)

     return x_latent

def compute_LS(data,r_T,devices):
     num_samples=data.shape[0]
#      r_T = torch.linalg.norm(data.view(num_samples, -1), dim=1 )
     x_latent=latent_sample( num_samples,  devices , r_T,data.shape)

     return x_latent
     
     
     
if __name__ == "__main__":

    fichier0="/media/HDD1/Donnees_PIV_2D/vitesse_2D_devis_Gen/composante_UV512/1/train_pxw/0/center_red_pxw_B0012_UV.npy"
    q_0t = torch.from_numpy(np.load( fichier0, allow_pickle=True)) 
    # r_T = torch.linalg.norm(q_0t )
    # print('r_T=' r_T)
    fichier0="/media/HDD1/Donnees_PIV_2D/vitesse_2D_devis_Gen/composante_UV512/1/train_pxw/0/center_red_pxw_B0013_UV.npy"
    q_01 = torch.from_numpy(np.load( fichier0, allow_pickle=True)) 
    # r_T = torch.linalg.norm(q_0t )
    # print('r_T=' r_T)
    fichier0="/media/HDD1/Donnees_PIV_2D/vitesse_2D_devis_Gen/composante_UV512/1/train_pxw/0/center_red_pxw_B0014_UV.npy"
    q_02 = torch.from_numpy(np.load( fichier0, allow_pickle=True)) 
    fichier0="/media/HDD1/Donnees_PIV_2D/vitesse_2D_devis_Gen/composante_UV512/1/train_pxw/0/center_red_pxw_B0015_UV.npy"
    q_03 = torch.from_numpy(np.load( fichier0, allow_pickle=True)) 
    print(q_0t.shape)

    q_0=torch.stack([q_0t[0],q_01[0],q_02[0],q_03[0] ]).unsqueeze(1)
    print(q_0.shape)
    devices=get_device(gpu_index=4)
    shape=[4,1,256,256]
    # q_0 = torch.randn(*shape, device=devices)

    dim=2
    n=1
    num_samples=shape[0]
    r_T = torch.linalg.norm(q_0.view(num_samples, -1), dim=1 )
    # r_T = torch.linalg.norm(q_0 , dim= (1,2,3))
    print('r_T=',r_T.shape, r_T)

    x_latent=latent_sample( num_samples, n, devices ,dim,r_T,shape)

    norms_generated = torch.norm(x_latent.view(num_samples, -1), dim=1).numpy()
    print('norms_generated ',norms_generated )
    plt.figure(figsize=(10, 5)) 
    plt.hist(norms_generated, bins=100, density=True, alpha=0.5, label='Generated')
    plt.hist(r_T, bins=100, density=True, alpha=0.5, label='Empirical r_T')
    plt.legend()
    plt.title("Distribution des normes")

    import torchvision.transforms.functional as TF

    x = x_latent[0]  # shape: [1, 256, 256]
    x_rotated = TF.rotate(x, angle=45)  # ou 90, 180, etc.

    # Vérifie si norme reste la même
    print("Norme originale:", torch.norm(x))
    print("Norme après rotation:", torch.norm(x_rotated))
    plt.figure(figsize=(10, 5)) 
    # Vérifie si les histogrammes sont similaires
    plt.hist(x.numpy().flatten(), bins=100, alpha=0.5, label='Original')
    plt.hist(x_rotated.numpy().flatten(), bins=100, alpha=0.5, label='Rotated')
    plt.legend()
    plt.title("Histogramme après rotation")
    plt.show()