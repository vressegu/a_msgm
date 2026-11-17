import math
import os
import time
import imageio
from matplotlib import pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F 

from sigma_f_sf import sigma_f
from Get_device import get_device
from create_mkdir_or_not import create_mkdir_or_not, create_mkdir_or_not_0
from plot_spectrum import plot_spec, plot_spec_image
from sigmadbt_wlt_function import Wlt_psi, compute_nu, compute_velocity


# =============================================================================
# Opérateurs différentiels
# =============================================================================

def laplacian_h_boundaries(f, fc):
    return fc * (
        torch.cat([f[..., 1, 1:-1], f[..., -2, 1:-1], f[..., 1], f[..., -2]], dim=-1) -
        torch.cat([f[..., 0, 1:-1], f[..., -1, 1:-1], f[..., 0], f[..., -1]], dim=-1)
    )


def laplacian_h_nobc(f):
    return (
        f[..., 2:,  1:-1] + f[..., :-2, 1:-1] +
        f[..., 1:-1, 2:] + f[..., 1:-1, :-2] -
        4 * f[..., 1:-1, 1:-1]
    )


def laplacian_h(f, fc):
    delta_f = torch.zeros_like(f)
    delta_f[..., 1:-1, 1:-1] = laplacian_h_nobc(f)
    delta_f_bound = laplacian_h_boundaries(f, fc)
    nx, ny = f.shape[-2:]
    delta_f[..., 0,  1:-1] = delta_f_bound[..., :ny - 2]
    delta_f[..., -1, 1:-1] = delta_f_bound[..., ny - 2:2 * ny - 4]
    delta_f[..., 0]         = delta_f_bound[..., 2 * ny - 4:nx + 2 * ny - 4]
    delta_f[..., -1]        = delta_f_bound[..., nx + 2 * ny - 4:2 * nx + 2 * ny - 4]
    return delta_f


def arakawa_adv(q, u, v):
    fxp = (u[..., 1:-1, 1:] + u[..., 2:, 1:] + u[..., 1:-1, :-1] + u[..., 2:, :-1]) * \
          (q[..., 1:-1, 1:-1] + q[..., 2:, 1:-1]) + \
          0.5 * ((u[..., 1:-1, 1:] + u[..., 2:, 1:]) * (q[..., 1:-1, 1:-1] + q[..., 2:, 2:]) +
                 (u[..., 1:-1, :-1] + u[..., 2:, :-1]) * (q[..., 1:-1, 1:-1] + q[..., 2:, :-2]))

    fxm = (u[..., :-2, 1:] + u[..., :-2, :-1] + u[..., 1:-1, :-1] + u[..., 1:-1, 1:]) * \
          (q[..., 1:-1, 1:-1] + q[..., :-2, 1:-1]) + \
          0.5 * ((u[..., 1:-1, 1:] + u[..., :-2, 1:]) * (q[..., 1:-1, 1:-1] + q[..., :-2, 2:]) +
                 (u[..., :-2, :-1] + u[..., 1:-1, :-1]) * (q[..., 1:-1, 1:-1] + q[..., :-2, :-2]))

    fyp = (v[..., :-1, 2:] + v[..., :-1, 1:-1] + v[..., 1:, 1:-1] + v[..., 1:, 2:]) * \
          (q[..., 1:-1, 1:-1] + q[..., 1:-1, 2:]) + \
          0.5 * ((v[..., 1:, 1:-1] + v[..., 1:, 2:]) * (q[..., 1:-1, 1:-1] + q[..., 2:, 2:]) +
                 (v[..., :-1, 2:] + v[..., :-1, 1:-1]) * (q[..., 1:-1, 1:-1] + q[..., :-2, 2:]))

    fym = (v[..., :-1, 1:-1] + v[..., :-1, :-2] + v[..., 1:, :-2] + v[..., 1:, 1:-1]) * \
          (q[..., 1:-1, 1:-1] + q[..., 1:-1, :-2]) + \
          0.5 * ((v[..., 1:, 1:-1] + v[..., 1:, :-2]) * (q[..., 1:-1, 1:-1] + q[..., 2:, :-2]) +
                 (v[..., :-1, 1:-1] + v[..., :-1, :-2]) * (q[..., 1:-1, 1:-1] + q[..., :-2, :-2]))

    return -(fxp - fxm + fyp - fym) / 12


# =============================================================================
# Classe principale MSPDE
# =============================================================================

class MSPDE:
    def __init__(self, data_file, add_diss, folder, schedule, type_shedule,
                 alphaa, mean,normalize_data_type=None, advec_F_sto=True, forcage=True):
        self.normalize_data_type=normalize_data_type
        self.device       = get_device(gpu_index=1)
        self.forcage      = forcage
        self.advec_F_sto  = advec_F_sto
        arr_kwargs        = {'dtype': torch.float64, 'device': self.device}

        self.data_file = data_file

        # --- Paramètres physiques ---
        self.T  = 0.04404017864245354
        self.dx = 0.18330300000000221e-3   # [m]
        self.dy = 0.18330200000000474e-3   # [m]
        self.dt = 1e-7                     # [s]
        self.a0 = 5e-2                    # dissipation [m²/s]

        # Taille physique du domaine carré 66×66
        self.nx_grid =34
        self.ny_grid =34
        self.L = self.nx_grid * self.dx    # ~1.2e-2 m — taille physique du domaine
        print(f"Paramètres physiques : T={self.T:.2e} s, dx={self.dx:.2e} m, dy={self.dy:.2e} m, dt={self.dt:.2e} s, a0={self.a0:.2e} m²/s, L={self.L:.2e} m")

        self.T  = torch.tensor(self.T,  **arr_kwargs)
        self.dx = torch.tensor(self.dx, **arr_kwargs)
        self.dy = torch.tensor(self.dy, **arr_kwargs)
        self.dt = torch.tensor(self.dt, **arr_kwargs)
        self.a0 = torch.tensor(self.a0, **arr_kwargs)
        self.dT = torch.tensor(1.0,     **arr_kwargs)
        self.a1 = torch.tensor(1.0,     **arr_kwargs)
        self._initiate()
        # --- Paramètres spectraux ---
        self.J      = 5
        self.alpha0 = alphaa
        self.alpha  = alphaa
        self.beta   = 1
        self.L_spec = 4096
        self.N_rec  = 6
        self.a_norm = self._init_a_norm()
        print(f"[a_norm] a_norm = {self.a_norm:.4e} m²/s")

        self.schedule     = schedule
        self.type_shedule = type_shedule

        # --- Paramètres double gyre ---
        # omega calibré pour que la période soit ~100 dt (visible sur la simulation)
        self.dg_eps   = 0.5
        self.dg_omega = 2 * np.pi / (100 * self.dt.cpu().numpy())  # rad/s
        #self.A     = self.a0.cpu().numpy()  #/ np.pi
        self.A     = self.a0.cpu().numpy() *1e1#/ np.pi

    # =========================================================================
    # Double Gyre — domaine physique [0,L]² → normalisé [0,1]² en interne
    # =========================================================================

    def double_gyre_velocity(self, X_phys, Y_phys, t):
        """
        Champ de vitesse double gyre incompressible sur domaine carré.

        Paramètres
        ----------
        X_phys, Y_phys : np.ndarray — coordonnées physiques en mètres
        t              : float      — temps physique en secondes

        Retourne
        --------
        u, v : np.ndarray — champs de vitesse [m/s], norme ≈ a0
        """
        L   = self.L                      # taille physique du domaine [m]
        eps = self.dg_eps
        omega = self.dg_omega

        # 1) Normalisation spatiale : coordonnées physiques → [0, 1]
        xn = X_phys / L   # ∈ [0, 1]
        yn = Y_phys / L   # ∈ [0, 1]

        # 2) Mapping interne [0,1] → [0,2] pour avoir exactement 2 gyres en x
        #    Le stream function est :
        #    ψ(x,y) = A·sin(π·f(2xn))·sin(π·yn)
        #    ce qui donne div=0 par construction (∂u/∂x + ∂v/∂y = 0)
        x2 = 2.0 * xn     # ∈ [0, 2]

        # 3) Fonction f(x,t) — oscillation temporelle
        a_t = eps * np.sin(omega * t)
        b_t = 1.0 - 2.0 * eps * np.sin(omega * t)

        f     = a_t * x2**2 + b_t * x2         # ∈ [0, 2]
        df_dx = (2.0 * a_t * x2 + b_t) * 2.0   # dérivée par rapport à xn (chain rule ×2)
                                                 # puis on divise par L plus bas

        # 4) Amplitude : on veut norme ≈ a0 = 5e-2 m/s
        #    Le max de |u| est π·A et le max de |v| ≈ π·A·|df_dx|
        #    Pour eps=0 : df_dx=2, donc max|v|=2π·A → on pose A = a0/(π·√(1+4)) ≈ a0/(π·√5)
        #    Choix simple et robuste : A = a0 / π  (donne norme O(a0))
        A = self.a0.cpu().numpy()# / np.pi

        # 5) Champ de vitesse (coordonnées normalisées)
        #    u = -∂ψ/∂yn  →  divisé par L pour revenir en physique
        #    v = +∂ψ/∂xn  →  divisé par L pour revenir en physique
        u = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * yn) / L
        v =  np.pi * A * np.cos(np.pi * f) * np.sin(np.pi * yn) * df_dx / L

        return u, v

    def _get_physical_grid(self):
        """Retourne la grille physique 2D en mètres."""
        dx = self.dx.cpu().numpy()
        dy = self.dy.cpu().numpy()
        x  = np.linspace(0.0, (self.nx_grid - 1) * dx, self.nx_grid)
        y  = np.linspace(0.0, (self.ny_grid - 1) * dy, self.ny_grid)
        return np.meshgrid(x, y)   # X[j,i], Y[j,i]

    def _double_gyre_torch(self, t_val):
        """
        Retourne u_f, v_f (tenseurs PyTorch, shape compatibles avec rand_adv).
        u_f : (1,1,ny,nx-1)  —  staggered en x
        v_f : (1,1,ny-1,nx)  —  staggered en y
        """
        X, Y = self._get_physical_grid()
        u_np, v_np = self.double_gyre_velocity(X, Y, t_val)

        u_f = (torch.from_numpy(u_np).unsqueeze(0).unsqueeze(0)
               .to(self.device)[:, :, :, :-1])   # (1,1,ny,nx-1)
        v_f = (torch.from_numpy(v_np).unsqueeze(0).unsqueeze(0)
               .to(self.device)[:, :, :-1, :])   # (1,1,ny-1,nx)
        return u_f, v_f
    def _double_gyre_from_streamfunc_1(self, t_val):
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

        a_t = self.dg_eps * np.sin(self.dg_omega * t_val)
        b_t = 1.0 - 2.0 * self.dg_eps * np.sin(self.dg_omega * t_val)
        f   = a_t * x2**2 + b_t * x2

        # Stream function (ny, nx)
        psi_np  = self.A * np.sin(np.pi * f) * np.sin(np.pi * yn)

        # Même pipeline que _Wlt_stream_func
        psi_t   = torch.from_numpy(psi_np).unsqueeze(0).unsqueeze(0).to(self.device) 
        psi_pad =psi_t# F.pad(psi_t, pad=(1,1,1,1), mode='circular')   # (1,1,68,68)

        # compute_velocity retourne (1,1,68,67) et (1,1,67,68)
        u_f, v_f = compute_velocity(psi_pad, self.dx, self.dy)
        # ✅ PAS de slice :-1 — on garde les shapes tels quels

        return u_f, v_f
    def _double_gyre_from_streamfunc_2(self, t_val):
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

        a_t = self.dg_eps * np.sin(self.dg_omega * t_val)
        b_t = 1.0 - 2.0 * self.dg_eps * np.sin(self.dg_omega * t_val)
        fx   = a_t * x2**2 + b_t * x2
        fy   = a_t * y2**2 + b_t * y2

        # Stream function (ny, nx)
        psi_np  = self.A * np.sin(np.pi * fx) * np.sin(np.pi * yn)+self.A * np.sin(np.pi * xn) * np.sin(np.pi * fy)

        # Même pipeline que _Wlt_stream_func
        psi_t   = torch.from_numpy(psi_np).unsqueeze(0).unsqueeze(0).to(self.device) 
        psi_pad =psi_t# F.pad(psi_t, pad=(1,1,1,1), mode='circular')   # (1,1,68,68)

        # compute_velocity retourne (1,1,68,67) et (1,1,67,68)
        u_f, v_f = compute_velocity(psi_pad, self.dx, self.dy)
        # ✅ PAS de slice :-1 — on garde les shapes tels quels

        return u_f, v_f
    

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

     
    # def _check_divergence(self, label=""):
    #     """
    #     Vérifie div=0 analytiquement — pas via np.gradient qui introduit
    #     des erreurs numériques O(dx²).
    #     """
    #     X, Y  = self._get_physical_grid()
    #     t_val = self.t.cpu().numpy() if isinstance(self.t, torch.Tensor) else float(self.t)
    #     L     = self.L
    #     eps   = self.dg_eps
    #     omega = self.dg_omega

    #     xn = X / L
    #     yn = Y / L
    #     x2 = 2.0 * xn

    #     a_t    = eps * np.sin(omega * t_val)
    #     b_t    = 1.0 - 2.0 * eps * np.sin(omega * t_val)
    #     f      = a_t * x2**2 + b_t * x2
    #     df_dxn = (2.0 * a_t * x2 + b_t) * 2.0
    #     A      = self.a0.cpu().numpy() / np.pi

    #     # Dérivées analytiques exactes
    #     dudx = -(np.pi**2 / L**2) * A * np.cos(np.pi * f) * df_dxn * np.cos(np.pi * yn)
    #     dvdy = +(np.pi**2 / L**2) * A * np.cos(np.pi * f) * df_dxn * np.cos(np.pi * yn)

    #     div = dudx + dvdy  # = 0 exactement par construction
    #     print(f"[div analytique {label}] max|∇·u| = {np.abs(div).max():.2e}")  # → 0.00e+00
  
    def _check_divergence(self, label=""):
        """Vérifie ∇·u ≈ 0 (debug)."""
        X, Y   = self._get_physical_grid()
        t_val  = self.t.cpu().numpy() if isinstance(self.t, torch.Tensor) else float(self.t)
        u, v   = self.double_gyre_velocity(X, Y, t_val)
        dx, dy = self.dx.cpu().numpy(), self.dy.cpu().numpy()
        div    = np.gradient(u, dx, axis=1) + np.gradient(v, dy, axis=0)
        print(f"[div check {label}] max|∇·u| = {np.abs(div).max():.2e}")
    def _check_divergence_discrete(self, label=""):
        """
        Vérifie la divergence DISCRETE sur la grille staggerée —
        c'est ce qu'Arakawa utilise réellement.
        """
        t_val    = self.t.cpu().numpy() if isinstance(self.t, torch.Tensor) else float(self.t)
        u_f, v_f = self._double_gyre_from_streamfunc(t_val)

        # u_f : (1,1,ny,nx-1)  — faces verticales
        # v_f : (1,1,ny-1,nx)  — faces horizontales
        u = u_f.squeeze().cpu().numpy()   # (ny, nx-1)
        v = v_f.squeeze().cpu().numpy()   # (ny-1, nx)

        # Divergence discrète : différences finies sur la grille staggerée
        # Sur les cellules intérieures (ny-1) x (nx-1)
        div_discrete = (u[1:, :] - u[:-1, :]) + (v[:, 1:] - v[:, :-1])

        print(f"[div discrete {label}] max|div| = {np.abs(div_discrete).max():.2e}")
        print(f"[div discrete {label}] mean|div|= {np.abs(div_discrete).mean():.2e}")



        self.a_norm = self._init_a_norm()
        print(f"[a_norm] a_norm = {self.a_norm:.4e} m²/s²")
        stream_f    = self.stream_f * torch.sqrt(self.a0 / self.a_norm)
        u_noise, v_noise = compute_velocity(stream_f, self.dx, self.dy)


        # u_f, v_f = self._double_gyre_from_streamfunc(t_val)

        # u_f : (1,1,ny,nx-1)  — faces verticales
        # v_f : (1,1,ny-1,nx)  — faces horizontales
        u = u_noise.squeeze().cpu().numpy()   # (ny, nx-1)
        v = v_noise.squeeze().cpu().numpy()   # (ny-1, nx)

        # Divergence discrète : différences finies sur la grille staggerée
        # Sur les cellules intérieures (ny-1) x (nx-1)
        div_discrete = (u[1:, :] - u[:-1, :]) + (v[:, 1:] - v[:, :-1])

        print(f"[noise div discrete {label}] max|div| = {np.abs(div_discrete).max():.2e}")
        print(f"[noise div discrete {label}] mean|div|= {np.abs(div_discrete).mean():.2e}")

        # max|div_discrete| ~ 1e-10  → ✅ parfait, rien à faire
        # max|div_discrete| ~ 1e-3   → ⚠️  acceptable pour transport passif
        # max|div_discrete| ~ 1e+0   → ❌  problème, le traceur va diverger

    # =========================================================================
    # Forçage isotrope (Kraichnan)
    # =========================================================================

    def forcage_init(self, t):
        """Initialise le forçage spectral aléatoire avec translation oscillante."""
        nx, ny = self.nx_grid, self.ny_grid
        dx     = self.dx.cpu().numpy()

        # Translation oscillante
        cx, cy = self._c_t(t)

        k       = np.fft.fftfreq(nx, d=dx / (2 * np.pi))
        kx, ky  = np.meshgrid(k, k, indexing='ij')
        k2      = kx**2 + ky**2
        k_mag   = np.sqrt(k2)

        # Masque spectral
        k_min, self.k_max = 0, 2000
        forcing_mask      = (k_mag >= k_min) & (k_mag <= self.k_max)

        # Phase de translation
        phase_shift = np.exp(-1j * (kx * cx + ky * cy))

        # Bruit complexe + masque + phase
        np.random.seed(42)
        fx_hat = ((np.random.randn(nx, nx) + 1j * np.random.randn(ny, ny))
                  * forcing_mask * phase_shift)

        # Normalisation énergie
        energy = np.sum(np.abs(fx_hat)**2)
        fx_hat *= np.sqrt(1.0 / (energy + 1e-10))

        fx = np.fft.ifft2(fx_hat).real

        # Mise à l'échelle vers E_target
        E_current = np.mean(fx**2)
        E_target  = self.a0.cpu().numpy()**2   # ← cohérent avec a0 = 5e-2 m/s
        fx        *= np.sqrt(E_target / (E_current + 1e-16))

        self.tau_pfx = (torch.as_tensor(fx, dtype=torch.float64, device=self.device)
                        .unsqueeze(0).unsqueeze(0))

    def _c_t(self, t):
        """Translation oscillante pour le forçage."""
        a, omega = 5.0, 500000.0
        if isinstance(t, torch.Tensor):
            t = t.cpu().numpy()
        return a * np.sin(omega * t), a * np.cos(omega * t)

    # =========================================================================
    # Bruit wavelet (champ stochastique)
    # =========================================================================

    def _init_a_norm(self):
        u_noise, v_noise = self._Wlt_stream_func(self.dt)
        u_nois = u_noise
        v_nois = v_noise
        # u : on ajoute une colonne (dim=2)
        u_noise_s = torch.cat((u_nois, u_nois[:, :,:, 0:1]), dim=3)
        # v : on ajoute une ligne (dim=1)
        v_noise_s = torch.cat((v_nois, v_nois[:,:, 0:1, :]), dim=2)
        self.u_noise_f = u_noise
        self.v_noise_f = v_noise 
        return torch.mean(u_noise_s**2+v_noise_s**2)*self.dt /2


    def _Wlt_stream_func(self, dt):
        dbt      = torch.randn((self.q_0.shape[0], 1, 32,32), device=self.device) * torch.sqrt(dt)
        sigma_dbt = sigma_f(dbt, self.a1, self.J, self.alpha, self.beta,
                            dt, self.dx, self.dy, self.device)
        stream_f  = sigma_dbt / dt
        self.stream_f = F.pad(stream_f, pad=(1, 1, 1, 1), mode='circular')
        U, V = compute_velocity(self.stream_f, self.dx, self.dy)
        return U, V

    def compute_noises(self):
        self._Wlt_stream_func(self.dt)
        # self.a_norm = self._init_a_norm()
        stream_f    = self.stream_f * torch.sqrt(self.a0 / self.a_norm)
        u_noise, v_noise = compute_velocity(stream_f, self.dx, self.dy)

        u_nois = u_noise.squeeze(0).squeeze(0)
        v_nois = v_noise.squeeze(0).squeeze(0)
        u_s    = torch.cat([u_nois, u_nois[:, 0:1]],  dim=1)
        v_s    = torch.cat([v_nois, v_nois[0:1, :]], dim=0)

        return u_nois, u_noise, u_s, v_nois, v_noise, v_s


    # =========================================================================
    # Initialisation et sauvegarde
    # =========================================================================

    def _initiate(self):
        q_over_f000 = (torch.from_numpy(np.load(self.data_file, allow_pickle=True))
                       .unsqueeze(1).to(self.device))
        print(f"Loaded data from {self.data_file} with shape {q_over_f000.shape}")
        self.q_0     = q_over_f000[0:3000, 0, :, :].unsqueeze(1).clone()
        self.r_0     = torch.linalg.norm(self.q_0.view(self.q_0.shape[0], -1), dim=1)
        self.q_00    = F.pad(self.q_0, pad=(1, 1, 1, 1), mode='circular')
        # print(f"Loaded data from {self.data_file} with shape {self.q_over_f0.shape}")
        self.q_over_f0  = q_over_f000[0:3000, 0, :, :].unsqueeze(1).clone()
        self.q_over_f00 = F.pad(self.q_over_f0, pad=(1, 1, 1, 1), mode='circular')
        print(f"Loaded data from {self.data_file} with shape {self.q_over_f0.shape}")
    # def save_data(self, filename):
    #     arr = self.q_over_f0[0][0].cpu().numpy()
    #     np.save(self.folder_U + filename, arr)
    #     plt.imsave(self.folder_U + filename + '.jpg', arr, vmin=-3, vmax=3)

    def step_0(self):
        self._initiate()
        # self.save_data('0')

    # =========================================================================
    # Dossiers de sortie
    # =========================================================================

    def _generate_folder(self, add_diss, folder, n_steps):
        if self.forcage:
            aa=f'A_{self.A}_dg_eps_{self.dg_eps}_34_dg_omega_{self.dg_omega}'
        else:
            aa = ''

        if self.schedule:
            suffix = f"nu_sdl_{self.type_shedule}" if add_diss else f"sdl_{self.type_shedule}"
            chemin = f"{folder}_{self.alpha}_{self.dt}_{suffix}_{self.iter}"
        else:
            if add_diss:
                chemin = f"{folder}_{self.alpha}_{self.dt}_nu"
            elif self.forcage:
                if self.advec_F_sto:
                # chemin = f"{folder}_{self.alpha}_{self.dt}_kmax_{self.k_max}"
                    chemin = f"{folder}_{self.alpha}_{self.dt}_fsto_nstep_{n_steps}_"+aa
                else:
                    chemin = f"{folder}_{self.alpha}_{self.dt}_fdet_nstep_{n_steps}_"+aa
            else:
                chemin = f"{folder}_{self.alpha}_{self.dt}_stp_nstep_{n_steps}_"+aa

        create_mkdir_or_not([chemin])
        # dirs = {
        #     # 'U':    chemin + "/U/",
        #     # 'V':    chemin + "/V/",
        #     # 'spec': chemin + f"/spec_UV_{self.advec_F_sto}/",
        #     # 'ener': chemin + "/energy/",
        #     'spec_img': chemin + f"/spec_UV_{self.advec_F_sto}_images/"
        # }
        # for d in dirs.values():
        #     create_mkdir_or_not([d])
        return chemin +"/"
        # return dirs['spec_img'] 
        # return dirs['U'], dirs['V'], dirs['spec'], dirs['ener']

    # =========================================================================
    # Dérivées temporelles
    # =========================================================================

    def compute_time_derivatives(self, n, u_noise, v_noise, nu):
        """
        Calcule dq/dt = advection_stochastique + [dissipation] + advection_double_gyre
        """
        # --- Terme stochastique ---
        dt0 = -self.rand_adv(self.q_over_f00, u_noise, v_noise)
        dt_q = dt0 + nu * self.var_laplacian_h(self.q_over_f00) if add_diss else dt0

        if  self.forcage:

            # --- Double gyre : champ de vitesse physique → tenseurs PyTorch ---
            t_val  = self.t.cpu().numpy() if isinstance(self.t, torch.Tensor) else float(self.t)
            # u_f, v_f = self._double_gyre_torch(t_val)
            # u_f, v_f = self._double_gyre_torch(t_val)
            u_f, v_f = self._double_gyre_from_streamfunc(t_val)


            # --- Visualisation périodique ---
            folderss="/media/HDD1/Resultats/Projet_git_results/Stochastica/"+f"A_{self.A}_dg_eps_{self.dg_eps}_34_dg_omega_{self.dg_omega}"
            if self.normalize_data_type=='cent_pxw':
                if not os.path.exists(folderss):
                    os.makedirs(folderss)
                if n % 10 == 0 and n <= 500:
                        X, Y   = self._get_physical_grid()
                        u_np, v_np = self._double_gyre_from_streamfunc( t_val)
                        # print('u-np shape:', u_np.shape, 'v_np shape:', v_np.shape,X.shape, Y.shape)
                        # print('u_np shape:', u_np.shape, 'v_np shape:', v_np.shape,X.shape, Y.shape)
                                    # u : on ajoute une colonne (dim=2)
                        u_np, v_np=u_np[:,:,:-2,:-1], v_np[:,:,:-1,:-2] 
                        # print('u-np shape:', u_np.shape, 'v_np shape:', v_np.shape,X[:-2,:-2] .shape, Y[:-2,:-2].shape)

                        # print('u_np shape:', u_np.shape, 'v_np shape:', v_np.shape,X.shape, Y.shape)
                        fig, ax = plt.subplots(2,1,figsize=(6, 6))
                        ax[0].quiver(X[:-2,:-2] , Y[:-2,:-2] , u_np.squeeze().cpu().numpy() , v_np.squeeze().cpu().numpy() )
                        # ax.quiver(X[::4, ::4], Y[::4, ::4], u_np[::4, ::4], v_np[::4, ::4])
                        ax[0].set_title(f"Double gyre — n={n},  t={t_val:.2e} s")
                        ax[0].set_xlabel("x [m]");  ax[0].set_ylabel("y [m]")
                        ax[0].set_aspect('equal')

                        im = ax[1].imshow(u_np.squeeze().cpu().numpy() )
                        # ax.quiver(X[::4, ::4], Y[::4, ::4], u_np[::4, ::4], v_np[::4, ::4])
                        ax[1].set_title(f"Double gyre — n={n},  t={t_val:.2e} s")
                        ax[1].set_xlabel("x [m]");  ax[1].set_ylabel("y [m]")
                        ax[1].set_aspect('equal')
                        fig.colorbar(im, ax=ax[1])
                        fig.savefig(folderss + f'/double_gyre_{n}.png', dpi=150)
                        plt.close(fig)

            # --- Advection par le double gyre ---
            # print('self.q_over_f00',self.q_over_f00.shape, 'u_f', u_f.shape, 'v_f', v_f.shape)
            adv_gyre = self.rand_adv(self.q_over_f00, u_f / self.dx, v_f / self.dy)

            if self.advec_F_sto:
                return dt_q + adv_gyre
            else:
                return adv_gyre   # pas de bruit stochastique, juste le gyre
        else:
            return dt_q  # pas de forçage, juste stochastique + dissipation (si add_diss)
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

    # =========================================================================
    # Schedulers pour alpha
    # =========================================================================

    def alpha_exp_scheduler(self, iteration, N0, tau, alpha, alpha_prime):
        if iteration < N0:
            return alpha
        return alpha_prime + (alpha - alpha_prime) * math.exp(-(iteration - N0) / float(tau))

    def alpha_cosine_scheduler(self, iteration, N0, T, alpha, alpha_prime):
        if iteration < N0:
            return alpha
        if iteration >= N0 + T:
            return alpha_prime
        progress = (iteration - N0) / float(T)
        return alpha_prime + 0.5 * (alpha - alpha_prime) * (1 + math.cos(math.pi * progress))

    def alpha_cyclic_scheduler(self, iteration, N0, T, alpha, alpha_prime):
        if iteration < N0:
            return alpha
        progress = ((iteration - N0) % T) / float(T)
        return alpha_prime + (alpha - alpha_prime) * 0.5 * (1 + math.cos(2 * math.pi * progress))

    def alpha_sigmoid_scheduler(self, iteration, N0, tau, alpha, alpha_prime):
        if iteration < N0:
            return alpha
        return alpha_prime + (alpha - alpha_prime) / (1 + math.exp((iteration - N0) / tau))

    def alpha_step_scheduler(self, iteration, N0, step_size, alpha, alpha_prime, factor=0.5):
        if iteration < N0:
            return alpha
        steps = (iteration - N0) // step_size
        return max(alpha_prime, alpha * (factor ** steps))

    def alpha_linear_scheduler(self, iteration, N0, T, alpha, alpha_prime):
        if iteration < N0:
            return alpha
        if iteration >= N0 + T:
            return alpha_prime
        progress = (iteration - N0) / float(T)
        return alpha + (alpha_prime - alpha) * progress

    def _apply_scheduler(self, n, tau, Alpha, alpha_prime):
        """Applique le scheduler sélectionné."""
        s = self.type_shedule
        if s == "acs":
            self.alpha = self.alpha_cosine_scheduler(n, self.iter, tau, self.alpha, alpha_prime)
        elif s == "aes":
            self.alpha = self.alpha_exp_scheduler(n, self.iter, tau, Alpha, alpha_prime)
        elif s == "als":
            self.alpha = self.alpha_linear_scheduler(n, self.iter, tau, self.alpha, alpha_prime)
        elif s == "asts":
            self.alpha = self.alpha_step_scheduler(n, self.iter, tau, self.alpha, alpha_prime, factor=0.5)
        elif s == "acys":
            self.alpha = self.alpha_cyclic_scheduler(n, self.iter, tau, self.alpha, alpha_prime)
        elif s == "asis":
            self.alpha = self.alpha_sigmoid_scheduler(n, self.iter, tau, self.alpha, alpha_prime)

    # =========================================================================
    # Boucle principale
    # =========================================================================

    # def run(self):
    #     self.t =   0.0
    #     self.forcage_init(0)

    #     n_steps  = 10000 
    #     self.iter = 150
    #     # self.folder_U, self.folder_V, self.folder_spec_UV, self.chemin_new_dossier_energ = \
    #     #     self._generate_folder(add_diss, folder)
        
    #     self.folder_spec_UV = \
    #         self._generate_folder(add_diss, folder, n_steps)

    #     self.step_0()

    #     # JIT trace des opérateurs (une seule fois)
    #     self.rand_adv        = torch.jit.trace(arakawa_adv,       (self.q_over_f00, self.u_noise_f, self.v_noise_f))
    #     self.var_laplacian_h = torch.jit.trace(laplacian_h_nobc,  (self.q_over_f0,))

    #     u_nois, _, u_s, v_nois, _, v_s = self.compute_noises()

    #     nu = compute_nu(u_s, v_s, self.dx, self.dy, self.dt) if add_diss else ''

    #     plot_spec_image(self.advec_F_sto, self.forcage, self.q_over_f0, self.q_0,
    #                     self.q_over_f00.cpu(), self.q_00.cpu(),
    #                     u_nois.cpu(), v_nois.cpu(),
    #                     self.dx.cpu().numpy(), self.dy.cpu().numpy(),
    #                     0, self.folder_spec_UV, self.alpha, add_diss,self.normalize_data_type)

    #     # Paramètres scheduler
    #     tau, Alpha, alpha_prime = 5, self.alpha, (11/3 if self.alpha == 1 else 1)

    #     normes = []
 
 

        
    #     for n in range(1, n_steps+1):
    #         self.t = n * self.dt

    #         if self.schedule:
    #             self._apply_scheduler(n, tau, Alpha, alpha_prime)

    #         u_nois, u_noise, _, v_nois, v_noise, _ = self.compute_noises()

    #         self.step(n, u_noise / self.dx, v_noise / self.dy, nu)

    #         r_T = torch.linalg.norm(self.q_over_f0.view(self.q_over_f0.shape[0], -1), dim=1)
    #         normes.append(r_T[0].cpu().numpy())

 

            
            

    #         if   n  == n_steps :
    #             plot_spec_image(self.advec_F_sto, self.forcage,
    #                             self.q_over_f0, self.q_0,
    #                             self.q_over_f00.cpu(), self.q_00.cpu(),
    #                             u_nois.cpu(), v_nois.cpu(),
    #                             self.dx.cpu().numpy(), self.dy.cpu().numpy(),
    #                             n, self.folder_spec_UV, self.alpha, add_diss,self.normalize_data_type)

    #         del u_nois, v_nois, u_noise, v_noise
 

    def run(self):
            self.t =   0.0
            self.forcage_init(0)

            n_steps  = 2000
            self.iter = 150
            # self.folder_U, self.folder_V, self.folder_spec_UV, self.chemin_new_dossier_energ = \
            #     self._generate_folder(add_diss, folder)
            
            self.folder_spec_UV = \
                self._generate_folder(add_diss, folder, n_steps)

            self.step_0()

            # JIT trace des opérateurs (une seule fois)
            self.rand_adv        = torch.jit.trace(arakawa_adv,       (self.q_over_f00, self.u_noise_f, self.v_noise_f))
            self.var_laplacian_h = torch.jit.trace(laplacian_h_nobc,  (self.q_over_f0,))

            u_nois, _, u_s, v_nois, _, v_s = self.compute_noises()

            nu = compute_nu(u_s, v_s, self.dx, self.dy, self.dt) if add_diss else ''

            # plot_spec_image(self.advec_F_sto, self.forcage, self.q_over_f0, self.q_0,
            #                 self.q_over_f00.cpu(), self.q_00.cpu(),
            #                 u_nois.cpu(), v_nois.cpu(),
            #                 self.dx.cpu().numpy(), self.dy.cpu().numpy(),
            #                 0, self.folder_spec_UV, self.alpha, add_diss,self.normalize_data_type)

            # Paramètres scheduler
            tau, Alpha, alpha_prime = 5, self.alpha, (11/3 if self.alpha == 1 else 1)

            normes = []

                    # Avant la boucle — initialise le writer pour q_over_f0
            cmap='viridis'
            video_q_path = self.folder_spec_UV + f"q_over_f0_{self.normalize_data_type}_{n_steps}_{self.alpha}_{cmap}.mp4"
            duration=20
            FPS=n_steps/(50*duration)
            print('fps:',FPS)
            writer_q = imageio.get_writer(video_q_path, fps=FPS)
            # writer_q = imageio.get_writer(video_q_path, fps=n_steps/duration, codec='libx264', quality=8)

            def frame_q(tensor, cmap,n, vmin=None, vmax=None):
                data = tensor[0, 0].cpu().numpy()
                fig, ax = plt.subplots(figsize=(5.12, 5.12), dpi=100)
                # ax.imshow(data,   vmin=vmin, vmax=vmax, origin='lower')
                ax.imshow(data, cmap=cmap,  vmin=vmin, vmax=vmax, origin='upper')
                ax.axis('off')
                ax.set_title(f"iter {n}  (t={n*self.dt:.7f}s)")
                fig.subplots_adjust(left=0, right=1, top=0.95, bottom=0)  # top=0.95 laisse de la place au titre
                fig.canvas.draw()
                image = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
                plt.close(fig)
                
                # 512px / 100 dpi = 5.12 pouces → divisible par 16 ✓
                # fig, ax = plt.subplots(figsize=(5.12, 5.12), dpi=100)
                
                # im = ax.imshow(data,  vmin=vmin, vmax=vmax, origin='lower')
                # # im = ax.imshow(data, cmap='RdBu_r', vmin=vmin, vmax=vmax, origin='lower')
                # # plt.colorbar(im, ax=ax, fraction=0.046)
                # ax.set_title(f"q/f₀  —  iter {n}  (t={n*self.dt:.2f})")
                # fig.tight_layout()
                # fig.canvas.draw()
                # image = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
                # plt.close(fig)
                return image

            # Calcule les bornes couleur sur l'état initial (pour cohérence temporelle)
            q0_np = self.q_over_f0[0, 0].cpu().numpy()
            vmin, vmax = -5,5#q0_np.min()+5,  q0_np.max()-5# q0_np.min(),  q0_np.max()
            if self.normalize_data_type=="center_only":
                vmin=-4
                vmax=4
            elif self.normalize_data_type=="centerer_spmean":
                vmin=-9
                vmax=1
            elif self.normalize_data_type=="centerer_spmean_stdgl":
                vmin=-3
                vmax=3
            elif self.normalize_data_type=="cent_pxw":
                vmin=-3
                vmax=3

            # Frame initiale (n=0)
            writer_q.append_data(frame_q(self.q_over_f0,cmap, n=0, vmin=vmin, vmax=vmax))

            

            
            for n in range(1, n_steps):
                self.t = n * self.dt

                if self.schedule:
                    self._apply_scheduler(n, tau, Alpha, alpha_prime)

                u_nois, u_noise, _, v_nois, v_noise, _ = self.compute_noises()

                self.step(n, u_noise / self.dx, v_noise / self.dy, nu)

                r_T = torch.linalg.norm(self.q_over_f0.view(self.q_over_f0.shape[0], -1), dim=1)
                normes.append(r_T[0].cpu().numpy())

                # # Capture q_over_f0 tous les 50 pas (ajuste selon tes besoins)
                if n % 5000 == 0 or n == n_steps - 1:
                    print(f"Appending frame for n={n} to video...")
                # if n % 50 == 0 or n == n_steps - 1:
                #     writer_q.append_data(frame_q(self.q_over_f0,cmap, n, vmin, vmax))
                writer_q.append_data(frame_q(self.q_over_f0,cmap, n, vmin, vmax))

                
                

                # if n % 100 == 0 or n == n_steps - 1:
                #     plot_spec_image(self.advec_F_sto, self.forcage,
                #                     self.q_over_f0, self.q_0,
                #                     self.q_over_f00.cpu(), self.q_00.cpu(),
                #                     u_nois.cpu(), v_nois.cpu(),
                #                     self.dx.cpu().numpy(), self.dy.cpu().numpy(),
                #                     n, self.folder_spec_UV, self.alpha, add_diss,self.normalize_data_type)

                del u_nois, v_nois, u_noise, v_noise
            # np.save(self.folder_spec_UV + "last_data.npy", self.q_over_f0.cpu().numpy())
            writer_q.close()
            print(f"Vidéo sauvegardée : {video_q_path}")


# =============================================================================
# Point d'entrée
# =============================================================================

if __name__ == "__main__":
 

        mean   = torch.rand(1, 1, 32,32)
        folders = "/media/HDD1/Resultats/presentation_soutenance/A_MSGM_ICLR_DATA/"

        Folders="/media/HDD1/Resultats/presentation_soutenance/A_MSGM_ICLR_DATA/true_data_iclr_32/"
        list_fichiers = [f for f in os.listdir(Folders) if f.endswith(".npy")]

        mean   = torch.rand(1, 1, 32,32)
        for fichier0 in list_fichiers:
                fichier0 =  os.path.join(Folders, fichier0)
                print(f"Loading data from {fichier0}...")
                name_fichier = fichier0.split('/')[-1].split('.')[0].split('_2_data_or')[0]
                # name_fichier = fichier0.split('/')[-1].split('.')[0].split('_Serie_')[0]
                print(f"=== Simulation pour {name_fichier} ===")
    # for fichier0 in list_fichiers:
    #     name_fichier = fichier0.split('/')[-1].split('.')[0].split('_Serie_')[0]
    #     print(f"=== Simulation pour {name_fichier} ===")
            # if name_fichier=="cent_pxw":
                for add_diss in [False]:
                    for alphaa in [1 ]:
                        for Forcage in [False, True]:
                            print(f"--- add_diss={add_diss} alpha={alphaa} Forcage={Forcage} ---")
                            if Forcage:
                                for adv_F_sto in [True ]:
                                    if adv_F_sto:
                                        folder = folders+f"/MSGM_diffusion_forcage_sto256_{name_fichier}/"
                                        create_mkdir_or_not([folder])
                                    else:
                                        folder = folders+f"/MSGM_diffusion_forcage_det256_{name_fichier}/"
                                        create_mkdir_or_not([folder])

                                    for schedule in [False]:
                                        if schedule:
                                            for type_schedule in ["aes", "als", "acs", "asts", "asis", "acys"]:
                                                start = time.time()
                                                mspde = MSPDE(fichier0, add_diss, folder, schedule,
                                                            type_schedule, alphaa, mean, forcage=Forcage, advec_F_sto=adv_F_sto,normalize_data_type=name_fichier)
                                                mspde.run()
                                                print(f"Temps : {time.time()-start:.2f}s | "
                                                    f"add_diss={add_diss} schedule={schedule} "
                                                    f"type={type_schedule} alpha={alphaa}")
                                        else:
                                            type_schedule = ''
                                            start = time.time()
                                            mspde = MSPDE(fichier0, add_diss, folder, schedule,
                                                        type_schedule, alphaa, mean, forcage=Forcage,normalize_data_type=name_fichier, advec_F_sto=adv_F_sto)
                                            mspde.run()
                                            print(f"Temps : {time.time()-start:.2f}s | "
                                                f"add_diss={add_diss} schedule={schedule} alpha={alphaa}")
                            else:
                                folder = folders+f"/MSGM_diffusion_sto_256_{name_fichier}/"
                                create_mkdir_or_not([folder])
                                adv_F_sto=False
                                for schedule in [False]:
                                        if schedule:
                                            for type_schedule in ["aes", "als", "acs", "asts", "asis", "acys"]:
                                                start = time.time()
                                                mspde = MSPDE(fichier0, add_diss, folder, schedule,
                                                            type_schedule, alphaa, mean, forcage=Forcage, advec_F_sto=adv_F_sto,normalize_data_type=name_fichier)
                                                mspde.run()
                                                print(f"Temps : {time.time()-start:.2f}s | "
                                                    f"add_diss={add_diss} schedule={schedule} "
                                                    f"type={type_schedule} alpha={alphaa}")
                                        else:
                                            type_schedule = ''
                                            start = time.time()
                                            mspde = MSPDE(fichier0, add_diss, folder, schedule,
                                                        type_schedule, alphaa, mean, forcage=Forcage,normalize_data_type=name_fichier, advec_F_sto=adv_F_sto)
                                            mspde.run()
                                            print(f"Temps : {time.time()-start:.2f}s | "
                                                f"add_diss={add_diss} schedule={schedule} alpha={alphaa}")