import time
import numpy as np 
import torch 
import pywt
from pytorch_wavelets import DWTForward, DWTInverse
from  compute_spectrum import PSD 
from  Get_device import get_device
import matplotlib.pyplot as plt


# plt.rcParams['text.usetex'] = False
# plt.rcParams['font.family'] = 'sans-serif'
# plt.rcParams['font.sans-serif'] = ['Arial']

# plt.ion()
def compute_velocity(  psi,dx,dy):
    """Compute geostrophic velocities (u,v) from streamfunction psi."""
    
    return -torch.diff(psi, dim=-1) /  dy, torch.diff(psi, dim=-2) /  dx


def spectrum_model_scale(j,J, alpha, beta):
    """
    Modèle du spectre en fonction de l'échelle j (2^j).
    """
    if j==J  :
    # if j==J or j==J-1 or j==J-2:
        alpha=4
        return 2**(alpha * j + beta)
    else:
        return 2**(alpha * j + beta)
def sigma_f000(func, a0, J, alpha, beta, dt, dx, dy, device):
    # DWT Forward
    dwt = DWTForward(J, wave='db8', mode='periodization').to(device)
    coeffs = dwt(func)
    Approx_j = coeffs[0]
    coeffs_detail = coeffs[1]

    # --- Pré-calculs vectorisés ---
    scales = 2 ** torch.arange(J, 0, -1, device=device)           # [2^J, 2^(J-1), ..., 2]
    kx_all = (2 * torch.pi) / (scales * dx)
    ky_all = (2 * torch.pi) / (scales * dy)
    kappa_all = torch.minimum(kx_all, ky_all)
    Nj_all = 3 * (2 ** torch.arange(J, device=device)) ** 2

    coef_s_all = kappa_all * (3/4) / Nj_all
    spectrum_j_all = a0 * spectrum_model_scale(torch.arange(J, 0, -1, device=device), alpha, beta)
    factor_all = torch.sqrt(coef_s_all * spectrum_j_all)      # facteur pour chaque niveau

    spectre0 = spectrum_j_all.flip(0)
    kappa0 = kappa_all.flip(0)

    # DWT Inverse (reconstruction séquentielle)
    idwt = DWTInverse(wave='db8', mode='periodization').to(device)

    for jj in range(J):
        wlt_phi_dbt = factor_all[jj] * coeffs_detail[J-1-jj]  # multiplication vectorisée
        coeff = (Approx_j, [wlt_phi_dbt])
        Approx_j = idwt(coeff)  # reconstruction niveau par niveau

    stream_func = Approx_j
    return stream_func.squeeze(1), spectre0, kappa0


def sigma_fop0(func, a0, J, alpha, beta, dt, dx, dy, device):
    dwt = DWTForward(J, wave='db4', mode='periodization').to(device) 
    coeffs = dwt(func)

    Approx_j = coeffs[0]
    coeffs_detail = coeffs[1]

    # Pré-calculs
    scales = 2 ** torch.arange(J, 0, -1, device=device)   # [2^J, 2^(J-1), ..., 2]
    kx_all = (2 * torch.pi) / (scales * dx)
    ky_all = (2 * torch.pi) / (scales * dy)
    kappa_all = torch.minimum(kx_all, ky_all)

    Nj_all = 3 * (2 ** torch.arange(J, device=device)) ** 2

    spectre0 = torch.empty(J, device=device)
    kappa0   = torch.empty(J, device=device)

    idwt = DWTInverse(wave='db4', mode='periodization').to(device)

    for jj in range(J):
        coef_funct = coeffs_detail[J-1-jj]

        kappa_j = kappa_all[jj]
        Nj = Nj_all[jj]
        coef_s = kappa_j * (3/4) / Nj

        spectrum_j = spectrum_model_scale(J-jj, alpha, beta)
        spectrum_j = a0 * spectrum_j

        spectre0[jj] = spectrum_j
        kappa0[jj] = kappa_j

        wlt_phi_dbt_norm = coef_funct
        wlt_phi_dbt = torch.sqrt(coef_s * spectrum_j) * wlt_phi_dbt_norm

        coeff = (Approx_j, [wlt_phi_dbt])
        Approx_j = idwt(coeff)

    stream_func = Approx_j
    return stream_func.squeeze(1), torch.flip(spectre0, [0]), torch.flip(kappa0, [0])

def sigma_f0(func,  a0, J, alpha, beta, dt,   dx, dy,  device):
    dwt = DWTForward(J, wave='db4', mode='periodization').to(device) 
    coeffs = dwt(func)
    # print("ici",coeffs[0].shape)

    spectre0 = []
    kappa0 = []
    stream_func = []
  
    Approx_j = coeffs[0]
    for jj in range(J):
        npx = int(2 **jj)  
        Nj = int(3 * ((npx)  ** 2)) 
        coef_funct =  coeffs[1][J-1-jj]
        #wlt_phi_dbt_norm = coef_funct * torch.sqrt(dt)
        wlt_phi_dbt_norm = coef_funct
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
        
        assert len(coef_funct) == len(wlt_phi_dbt_norm) == len(wlt_phi_dbt) , \
            "Les vecteurs n'ont pas la même dimension." 
         
        coeff = (
            Approx_j,  # Approximation (forme 4D)
            [
                wlt_phi_dbt  # Détail horizontal (forme 5D) [1,1,3,nx,nx] 
            ]
        )
        idwt = DWTInverse(wave='db4', mode='periodization').to(device)
        Approx_j = idwt(coeff)
        # print("Approx_j_j",Approx_j.squeeze(1) .shape)
    # Stream function
    stream_func = Approx_j 
    spectre0 = torch.flip(torch.tensor(spectre0) , dims=[0])
    kappa0 = torch.flip(torch.tensor(kappa0) , dims=[0])
    return stream_func.squeeze(1) 

def sigma_f(func,  a0, J, alpha, beta, dt,   dx, dy,  device):
    dwt = DWTForward(J, wave='db8', mode='periodization').to(device) 
    coeffs = dwt(func)
    # print("ici",coeffs[0].shape)

    spectre0 = []
    kappa0 = []
    stream_func = []
  
    Approx_j = coeffs[0]
    for jj in range(J):
        # print('j',jj,J,'jj',J-jj)
        npx = int(2 **jj)  
        Nj = int(3 * ((npx)  ** 2)) 
        coef_funct =  coeffs[1][J-1-jj]
        # print('coef_funct', coef_funct.shape, 'jj', jj, 'J', J)
        #wlt_phi_dbt_norm = coef_funct * torch.sqrt(dt)
        wlt_phi_dbt_norm = coef_funct
        # Calcul des fréquences kx et ky
        kx, ky = (2 * torch.pi) / ((2 ** (J-jj)) * dx), (2 * torch.pi) / ((2 ** (J-jj)) * dy)
        kappa_j = torch.minimum(kx, ky) 
        kappa0.append(kappa_j)
        
        # Calcul du spectre
        coef_s = kappa_j * (3 / 4) / Nj
        spectrum_j = spectrum_model_scale(  (J-jj), J, alpha, beta)
        spectrum_j = a0 * spectrum_j#*(2**(j + 1))
        spectre0.append(spectrum_j)
        
        spectrum = coef_s * spectrum_j
        # wlt_phi_dbt = torch.sqrt(spectrum ) * wlt_phi_dbt_norm
        wlt_phi_dbt = torch.sqrt(spectrum*(dx)**5/dt) * wlt_phi_dbt_norm
        
        assert len(coef_funct) == len(wlt_phi_dbt_norm) == len(wlt_phi_dbt) , \
            "Les vecteurs n'ont pas la même dimension." 
         
        coeff = (
            Approx_j,  # Approximation (forme 4D)
            [
                wlt_phi_dbt  # Détail horizontal (forme 5D) [1,1,3,nx,nx] 
            ]
        )
        idwt = DWTInverse(wave='db8', mode='periodization').to(device)
        Approx_j = idwt(coeff)
        # print("Approx_j_j",Approx_j.squeeze(1) .shape)
    # Stream function
    stream_func = Approx_j 
    spectre0 = torch.flip(torch.tensor(spectre0) , dims=[0])
    kappa0 = torch.flip(torch.tensor(kappa0) , dims=[0])
    return stream_func#.squeeze(1) 

def sigma_f_testa(func,  a0, J, alpha, beta, dt,   dx, dy,  device):
    dwt = DWTForward(J, wave='db4', mode='periodization').to(device) 
    coeffs = dwt(func)
    # print("ici",coeffs[0].shape)

    spectre0 = []
    kappa0 = []
    stream_func = []
  
    Approx_j = coeffs[0]
    for jj in range(J):
        npx = int(2 **jj)  
        Nj = int(3 * ((npx)  ** 2)) 
        coef_funct =  coeffs[1][J-1-jj]
        #wlt_phi_dbt_norm = coef_funct * torch.sqrt(dt)
        wlt_phi_dbt_norm = coef_funct
        # Calcul des fréquences kx et ky
        kx, ky = (2 * torch.pi) / ((2 ** (J-jj)) * dx), (2 * torch.pi) / ((2 ** (J-jj)) * dy)
        kappa_j = torch.minimum(kx, ky) 
        kappa0.append(kappa_j)
        
        # Calcul du spectre
        coef_s = kappa_j * (3 / 4) / Nj
        print('j',J-jj)


        spectrum_j = spectrum_model_scale(  (J-jj),J, alpha, beta)
        spectrum_j = a0 * spectrum_j#*(2**(j + 1))
        spectre0.append(spectrum_j)
        
        spectrum = coef_s * spectrum_j
        wlt_phi_dbt = torch.sqrt(spectrum) * wlt_phi_dbt_norm
        
        assert len(coef_funct) == len(wlt_phi_dbt_norm) == len(wlt_phi_dbt) , \
            "Les vecteurs n'ont pas la même dimension." 
         
        coeff = (
            Approx_j,  # Approximation (forme 4D)
            [
                wlt_phi_dbt  # Détail horizontal (forme 5D) [1,1,3,nx,nx] 
            ]
        )
        idwt = DWTInverse(wave='db4', mode='periodization').to(device)
        Approx_j = idwt(coeff)
        print('Approx_j',Approx_j.shape)
        # print("Approx_j_j",Approx_j.squeeze(1) .shape)
    # Stream function
    stream_func = Approx_j 
    spectre0 = torch.flip(torch.tensor(spectre0) , dims=[0])
    kappa0 = torch.flip(torch.tensor(kappa0) , dims=[0])
    return stream_func.squeeze(1), kappa0,spectre0
def spectrum_w_2d(u, J,dx,dy,device):
     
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
        # print('c_i', c_i.size())
        # energy = 0.5 * torch.sum(c_i**2) /(2**( i+1))
        energy = 0.5 * torch.sum(c_i**2) /(2**( J-1-i))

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

def compute_Sigma_f():
    device = get_device(gpu_index=0) 
    alpha =11/3
    beta =1
    arr_kwargs = {'dtype':torch.float64, 'device': device}
    dx=0.18330300000000221*1e-3
    dy=0.18330200000000474*1e-3
    dt=1*1e-7
    a0 = 5e-2
    J=8
    # T = torch.tensor( T, **arr_kwargs)
    dx = torch.tensor( dx, **arr_kwargs)
    dy = torch.tensor( dy, **arr_kwargs)
    dt = torch.tensor( dt, **arr_kwargs)
    a0 = torch.tensor( a0, **arr_kwargs) 

    dbt=torch.randn((1, 1, 256, 256),device=device)* torch.sqrt(dt)
    print("shape",dbt.shape)
    sigma_dbt,kappa0,spectre0=sigma_f(dbt, a0, J, alpha, beta, dt,   dx, dy,  device)
    sigma_dbt_dt=sigma_dbt / dt 

    return sigma_dbt_dt,kappa0,spectre0

def compute_sigma_f():
    device = get_device(gpu_index=0) 
    alpha =11/3
    beta =1
    arr_kwargs = {'dtype':torch.float64, 'device': device}
    dx=0.18330300000000221*1e-3
    dy=0.18330200000000474*1e-3
    dt=1*1e-7
    a0 = 5e-2
    J=8
    # T = torch.tensor( T, **arr_kwargs)
    dx = torch.tensor( dx, **arr_kwargs)
    dy = torch.tensor( dy, **arr_kwargs)
    dt = torch.tensor( dt, **arr_kwargs)
    a0 = torch.tensor( a0, **arr_kwargs) 
    dtt = torch.tensor( 1.0, **arr_kwargs)
    aa0 = torch.tensor( 1.0, **arr_kwargs) 

    dbt=torch.randn((1, 1, 256, 256),device=device)* torch.sqrt(dtt)
    print("shape",dbt.shape)
    # start= time.time()
    # sigma_dbt, spectre0, kappa0 =sigma_f(dbt, aa0, J, alpha, beta, dtt,   dx, dy,  device)
    # end = time.time()

    # print(f"Time   1 {end - start:.2f} seconds")


    # start0= time.time()
    # sigma_dbt    =sigma_f0(dbt, aa0, J, alpha, beta, dtt,   dx, dy,  device)
    # end0 = time.time()
    # print(f"Time   2 {end0 - start0:.2f} seconds")

    start = time.time()
    torch.cuda.synchronize()   # synchronise avant le début du chrono
    sigma_dbt, kappa0,spectre0 = sigma_f_testa(dbt, aa0, J, alpha, beta, dtt, dx, dy, device)
    # sigma_dbt, spectre0, kappa0 = sigma_f(dbt, aa0, J, alpha, beta, dtt, dx, dy, device)
    
    torch.cuda.synchronize()   # synchronise à la fin
    end = time.time()
    print(f"Time 1 {end - start:.2f} seconds")

    # start0 = time.time()
    # torch.cuda.synchronize()
    # sigma_dbt = sigma_f0(dbt, aa0, J, alpha, beta, dtt, dx, dy, device)
    # torch.cuda.synchronize()
    # end0 = time.time()
    # print(f"Time 2 {end0 - start0:.2f} seconds")


    stream_f=sigma_dbt / dtt 
    print("sigma_dbt_dt shape",stream_f.unsqueeze(1).shape)
    u_noise, v_noise=compute_velocity(stream_f,dx,dy)
    u_noise,v_noise=u_noise.squeeze(0) ,v_noise.squeeze(0) 
    

    print("U_noise shape",u_noise.shape)
    print("V_noise shape",v_noise.shape)
    u_noise_s=torch.cat((u_noise,u_noise[:,0:1]),dim=1) 
    v_noise_s=torch.cat((v_noise,v_noise[0:1,:]),dim=0)
    print("U_noise_s shape",u_noise_s.shape)
    print("V_noise_s shape",v_noise_s.shape) 
    UV_noise=  u_noise_s**2+v_noise_s**2 
    a_norm = (torch.mean(UV_noise)/2 )  
    print("a_norm", a_norm,  )
    # torch.mean(sigma_dbt_dt[0]**2+sigma_dbt_dt[1]**2)/2
    
    dbt=torch.randn((1, 1, 256, 256),device=device)* torch.sqrt(dt)
    # sigma_dbt , spectre0, kappa0=sigma_f(dbt, a0/a_norm, J, alpha, beta, dt,   dx, dy,  device)
    sigma_dbt, kappa0,spectre0 = sigma_f_testa(dbt, aa0, J, alpha, beta, dtt, dx, dy, device)
    stream_f=sigma_dbt / dt 
    print("sigma_dbt_dt shape",stream_f.unsqueeze(1).shape)
    u_noise, v_noise=compute_velocity(stream_f,dx,dy)
    u_noise,v_noise=u_noise.squeeze(0) ,v_noise.squeeze(0) 
    

    print("U_noise shape",u_noise.shape)
    print("V_noise shape",v_noise.shape)
    u_noise_s=torch.cat((u_noise,u_noise[:,0:1]),dim=1) 
    v_noise_s=torch.cat((v_noise,v_noise[0:1,:]),dim=0)
    print("U_noise_s shape",u_noise_s.shape)
    print("V_noise_s shape",v_noise_s.shape) 
    UV_noise=  u_noise_s**2+v_noise_s**2 
    a_check = (torch.mean(UV_noise)/2 )*dt  
    print("a_check", a_check,  )
    KJ , ewc = spectrum_w_2d(stream_f.unsqueeze(1) , J,dx,dy,device)

    param = {
        'dx': dx.cpu().numpy(),  # Grid spacing in x-axis
        'dy': dy.cpu().numpy(),  # Grid spacing in y-axis
    }
    psd = PSD(param, u_noise_s.cpu().numpy(), u_noise_s.cpu().numpy())
    ke_spec00 = psd.ke_spec0(  u_noise_s.cpu().numpy(), u_noise_s.cpu().numpy()) /2
    ke_spec_psi = psd.ke_spec_u(stream_f.cpu().numpy() )/2 


    
    kr_pwd=psd.kr**(-11/3)
    ke_spec_psi=(kr_pwd[1]/ke_spec_psi[1])*ke_spec_psi
    
    kj_pwd=psd.kr**(-5/3)
    ke_spec00=(kj_pwd[1]/ke_spec00[1])*ke_spec00

    kj=KJ**(-11/3)
    ewc =(kj[1]/ewc.cpu().numpy()[1])*ewc.cpu().numpy()




    plt.figure(figsize=(12, 6)) 
    plt.loglog(psd.kr, ke_spec_psi , marker='+',   label=' fourier SF2D'   )  
    plt.loglog(psd.kr, kr_pwd, marker='+',   label=' kr**(-11/3)'   ) 

    plt.loglog(KJ.cpu().numpy(), ewc , marker='o', label=" ondelette_torch")
    plt.loglog(KJ.cpu().numpy(), kj , marker='o', label=' kj**(-11/3)' )

    plt.loglog(psd.kr, ke_spec00, marker='*',   label=' fourier VF2D'   ) 
    plt.loglog(psd.kr, kj_pwd, marker='*',   label=' kr**(-5/3)'   ) 
    
    
    plt.title("fourier and wavelet spectrum of psi (stream funtion) and its velocity")
    plt.xlabel("Fréquence")
    plt.ylabel("Amplitude") 
    plt.legend(loc="upper right") 
    plt.tight_layout()  # Adjust layout to prevent overlap
    plt.show()

def compute_sigma_f0():
    device = get_device(gpu_index=0) 
    alpha =1 
    # alpha =11/3
    beta =1
    arr_kwargs = {'dtype':torch.float64, 'device': device}
    dx=0.18330300000000221*1e-3
    dy=0.18330200000000474*1e-3
    dt=1*1e-7
    a0 = 5e-2
    J=8
    # T = torch.tensor( T, **arr_kwargs)
    dx = torch.tensor( dx, **arr_kwargs)
    dy = torch.tensor( dy, **arr_kwargs)
    dt = torch.tensor( dt, **arr_kwargs)
    a0 = torch.tensor( a0, **arr_kwargs) 
    dtt = torch.tensor( 1.0, **arr_kwargs)
    aa0 = torch.tensor( 1.0, **arr_kwargs) 

    dbt=torch.randn((1, 1, 256, 256),device=device)* torch.sqrt(dt)
    print("shape",dbt.shape)
    

    start = time.time()
    torch.cuda.synchronize()   # synchronise avant le début du chrono
    sigma_dbt, kappa0,spectre0 = sigma_f_testa(dbt, aa0, J, alpha, beta, dtt, dx, dy, device)
    # sigma_dbt, spectre0, kappa0 = sigma_f(dbt, aa0, J, alpha, beta, dtt, dx, dy, device)
    
    torch.cuda.synchronize()   # synchronise à la fin
    end = time.time()
    print(f"Time 1 {end - start:.2f} seconds")
  
    stream_f=sigma_dbt / dt
    plt.figure( )
    plt.subplot(1, 2, 1)
    plt.imshow(  stream_f.squeeze().cpu().numpy() )
    plt.title('1')
    plt.colorbar()
    u_noise, v_noise=compute_velocity(stream_f,dx,dy)
    u_noise,v_noise=u_noise.squeeze(0) ,v_noise.squeeze(0) 
    u_noise_s=torch.cat((u_noise,u_noise[:,0:1]),dim=1) 
    v_noise_s=torch.cat((v_noise,v_noise[0:1,:]),dim=0)
    UV_noise=  u_noise_s**2+v_noise_s**2 
    a_norm = (torch.mean(UV_noise)/2 ) *dt   
    print("a_norm", a_norm, "\n"  )

    # dbt=torch.randn((1, 1, 256, 256),device=device)* torch.sqrt(dt)
    # sigma_dbt , spectre0, kappa0=sigma_f(dbt, a0/a_norm, J, alpha, beta, dt,   dx, dy,  device)
    # sigma_dbt, kappa0,spectre0 = sigma_f_testa(dbt, aa0, J, alpha, beta, dtt, dx, dy, device)
    stream_f0=sigma_dbt * torch.sqrt(a0/a_norm)/ dt

    
    plt.subplot(1, 2, 2)
    plt.imshow(  stream_f0.squeeze().cpu().numpy() )
    plt.title('2')
    plt.colorbar()
    # plt.show()
    print("sigma_dbt_dt shape",stream_f0.unsqueeze(1).shape)
    u_noise, v_noise=compute_velocity(stream_f0,dx,dy)
    u_noise,v_noise=u_noise.squeeze(0) ,v_noise.squeeze(0) 
    
 
    u_noise_s=torch.cat((u_noise,u_noise[:,0:1]),dim=1) 
    v_noise_s=torch.cat((v_noise,v_noise[0:1,:]),dim=0) 
    UV_noise=  u_noise_s**2+v_noise_s**2 
    a_check = (torch.mean(UV_noise)/2 )*dt  
    print("a_check 1", a_check,  "\n")

    dbt=torch.randn((1, 1, 256, 256),device=device)* torch.sqrt(dt)
    # sigma_dbt , spectre0, kappa0=sigma_f(dbt, a0/a_norm, J, alpha, beta, dt,   dx, dy,  device)
    sigma_dbt, kappa0,spectre0 = sigma_f_testa(dbt, a0/a_norm, J, alpha, beta, dtt, dx, dy, device)
    stream_f=sigma_dbt / dt 
    print("sigma_dbt_dt shape",stream_f.unsqueeze(1).shape)
    u_noise, v_noise=compute_velocity(stream_f,dx,dy)
    u_noise,v_noise=u_noise.squeeze(0) ,v_noise.squeeze(0) 
    
 
    u_noise_s=torch.cat((u_noise,u_noise[:,0:1]),dim=1) 
    v_noise_s=torch.cat((v_noise,v_noise[0:1,:]),dim=0) 
    UV_noise=  u_noise_s**2+v_noise_s**2 
    a_check = (torch.mean(UV_noise)/2 )*dt  
    print("a_check", a_check,  )

    KJ , ewc = spectrum_w_2d(stream_f.unsqueeze(1) , J,dx,dy,device)

    param = {
        'dx': dx.cpu().numpy(),  # Grid spacing in x-axis
        'dy': dy.cpu().numpy(),  # Grid spacing in y-axis
    }
    psd = PSD(param, u_noise_s.cpu().numpy(), u_noise_s.cpu().numpy())
    ke_spec00 = psd.ke_spec0(  u_noise_s.cpu().numpy(), u_noise_s.cpu().numpy()) /2
    ke_spec_psi = psd.ke_spec_u(stream_f.cpu().numpy() )/2 


    
    # kr_pwd=psd.kr**(-11/3)
    # ke_spec_psi=(kr_pwd[1]/ke_spec_psi[1])*ke_spec_psi
    
    # kj_pwd=psd.kr**(-5/3)
    # ke_spec00=(kj_pwd[1]/ke_spec00[1])*ke_spec00

    # kj=KJ**(-11/3)
    # ewc =(kj[1]/ewc.cpu().numpy()[1])*ewc.cpu().numpy()


    kr_pwd=psd.kr**(-1 )
    ke_spec_psi=(kr_pwd[1]/ke_spec_psi[1])*ke_spec_psi
    
    kj_pwd=psd.kr**(1)
    ke_spec00=(kj_pwd[1]/ke_spec00[1])*ke_spec00

    kj=KJ**(-1 )
    ewc =(kj[1]/ewc.cpu().numpy()[1])*ewc.cpu().numpy()




    plt.figure(figsize=(12, 6)) 
    plt.loglog(psd.kr, ke_spec_psi , marker='+',   label=' fourier SF2D'   )  
    plt.loglog(psd.kr, kr_pwd, marker='+',   label=' kr**(-11/3)'   ) 

    plt.loglog(KJ.cpu().numpy(), ewc , marker='o', label=" ondelette_torch")
    plt.loglog(KJ.cpu().numpy(), kj , marker='o', label=' kj**(-11/3)' )

    plt.loglog(psd.kr, ke_spec00, marker='*',   label=' fourier VF2D'   ) 
    plt.loglog(psd.kr, kj_pwd, marker='*',   label=' kr**(-5/3)'   ) 
    
    
    plt.title("fourier and wavelet spectrum of psi (stream funtion) and its velocity")
    plt.xlabel("Fréquence")
    plt.ylabel("Amplitude") 
    plt.legend(loc="upper right") 
    plt.tight_layout()  # Adjust layout to prevent overlap
    plt.show()

     


if __name__ == "__main__":  
    # compute_sigma_f()
    compute_sigma_f0()