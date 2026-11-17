import numpy as np
import matplotlib.pyplot as plt

class PSD:
    """Compute Power Spectral Density (PSD) of 2D field."""
    
    def __init__(self, param,u,v):
        #self.nx, self.ny = param['nx'], param['ny']
        self.nx, self.ny = u.shape[-1] , v.shape[-1]
        # print(self.nx)
        self.dx, self.dy = param['dx'], param['dy']
        #print("nx", self.nx,"ny", self.ny)
        assert self.nx % 2 == 0, 'Wavenumbers length in x-axis is not even'
        assert self.ny % 2 == 0, 'Wavenumbers length in y-axis is not even'

        # Create horizontal wavenumbers
        kx = np.fft.fftfreq(self.nx, self.dx/(2*np.pi))
        ky = np.fft.fftfreq(self.ny, self.dy/(2*np.pi))

        kx, ky = np.meshgrid(kx.astype('float64'), ky.astype('float64'), indexing='ij') 
        kh = np.sqrt(kx**2 + ky**2).flatten()

        # Create isotropic wavenumbers
        dkx, dky = 2*np.pi/(self.nx*self.dx), 2*np.pi/(self.ny*self.dy)
        self.dkr = np.sqrt(dkx**2 + dky**2)
        # print('kr', self.dkr)
        kmax = np.minimum(np.pi/self.dx, np.pi/self.dy)
        self.kr = np.arange(0, kmax, self.dkr, dtype=np.float64) # left border of bins
         
        # Create mask for integration over rings
        lower_bounds = self.kr[:,None]
        upper_bounds = np.concatenate((self.kr[1:], [self.kr[-1]+self.dkr]))[:,None] # handle the last bin separately
        self.mask = (kh >= lower_bounds) & (kh < upper_bounds) # shape: (nkr, nx*ny)

        # Convert left border of the bin to center
        self.kr += self.dkr/2 

    def ke_spec(self, u, v):        
        # Squared modulo of Fourier coefficients
        ke_hat = abs(np.fft.fft2(u))**2 + abs(np.fft.fft2(v))**2 
        ke_hat /= (self.nx*self.ny)**2 # for Parserval due to DFT
        
        # Sum over masked values for each ring
        ke_psd = (ke_hat.reshape(1,-1) * self.mask).sum(axis=-1) / self.dkr
        return ke_psd
    def ke_spec0(self, u, v):        
        # Apply Hamming window to u and v
        window_x = np.hamming(self.nx)[:, None]  # Hamming window in x direction
        window_y = np.hamming(self.ny)[None, :]  # Hamming window in y direction
        window = window_x * window_y            # Combine both windows to make 2D window

        u_windowed = u * window
        v_windowed = v * window

        # Squared modulo of Fourier coefficients
        ke_hat = abs(np.fft.fft2(u_windowed))**2 + abs(np.fft.fft2(v_windowed))**2
        ke_hat /= (self.nx * self.ny)**2  # Normalize for Parseval's theorem
        
        # Sum over masked values for each ring
        ke_psd = (ke_hat.reshape(1, -1) * self.mask).sum(axis=-1) / self.dkr
        return ke_psd
    def ke_spec_u(self, u ):        
        # Apply Hamming window to u and v
        window_x = np.hamming(self.nx)[:, None]  # Hamming window in x direction
        window_y = np.hamming(self.ny)[None, :]  # Hamming window in y direction
        window = window_x * window_y            # Combine both windows to make 2D window

        u_windowed = u * window
        #v_windowed = v * window

        # Squared modulo of Fourier coefficients
        ke_hat = abs(np.fft.fft2(u_windowed))**2 #+ abs(np.fft.fft2(v_windowed))**2
        ke_hat /= (self.nx * self.ny)**2  # Normalize for Parseval's theorem
        
        # Sum over masked values for each ring
        ke_psd = (ke_hat.reshape(1, -1) * self.mask).sum(axis=-1) / self.dkr
        return ke_psd

if __name__ == "__main__":
    
    # read data
    nx = 544
    ny = 740
    data = np.loadtxt('/media/HDD1/Donnees_PIV_2D/PIV_MPd(2x16x16_75%ov_ImgCorr)/B2000.txt', delimiter=';', skiprows=1)
    x = data[:,0].reshape(nx+1,ny).astype('float64')
    y = data[:,1].reshape(nx+1,ny).astype('float64')
    u = data[:,2].reshape(nx+1,ny).astype('float64')
    v = data[:,3].reshape(nx+1,ny).astype('float64')
    x = (x[1:,:] + x[:-1,:])/2 # interpolation in x axis
    y = (y[1:,:] + y[:-1,:])/2
    u = (u[1:,:] + u[:-1,:])/2
    v = (v[1:,:] + v[:-1,:])/2
    dx = abs(x[0,1] - x[0,0]) # I don't know the unit here 
    dy = abs(y[1,0] - y[0,0])

    # compute spectrum
    param = {'nx':nx, 'ny':ny, 'dx':dx, 'dy':dy}
    psd = PSD(param) 
    ke_psd = psd.ke_spec(u, v)
    ke_psd0 = psd.ke_spec0(u, v)

    # check Parseval
    print(f'Int. value in physical space = {(u**2 + v**2).mean()}')
    print(f'Int. value in spectral space = {ke_psd.sum() * psd.dkr}')

    # plot spectrum
    plt.figure()
    plt.loglog(psd.kr, ke_psd, label='data')
    plt.loglog(psd.kr, ke_psd0, label='data + hamming')
    plt.loglog(psd.kr, psd.kr**(-5/3), 'k--', label='-5/3')
    plt.title('Kinetic energy spectra')
    plt.xlabel('Isotropic wavenumbers')
    plt.ylabel('Spectral density')
    plt.grid(which='both', axis='both')
    plt.legend()
    plt.show()

