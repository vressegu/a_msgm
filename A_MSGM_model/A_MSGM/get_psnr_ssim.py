from argparse        import ArgumentParser
from numpy           import array, load
from numpy           import mean as np_mean
from os              import listdir
from os.path         import join
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity


def parse_args():
    parser = ArgumentParser()
    parser.add_argument('-sr_dir', '--sr', type=str,
                        help='path to sr data')
    parser.add_argument('-hr_dir', '--hr', type=str,
                        help='path to hr data', default='C:/Users/theo.voillemin/Pictures/BasesDeDonnees/Sentinel2/test/hr')
    return parser.parse_args()

def compute_psnr(im1, im2, data_range):
    p = psnr(im1, im2, data_range=2**data_range)
    return p

def compute_ssim(im1, im2, data_range):
    isRGB = im1.shape[-1] == 3
    s = structural_similarity(im1, im2, data_range=2**data_range, K1=0.01, K2=0.03, gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
             multichannel=False)
    return s

if __name__ == '__main__' :
    args = parse_args()

    sr_images = [f for f in listdir(args.sr) if 'wavelet_x' in f and '.npy' in f]

    all_psnr = []
    all_ssim = []

    for sr_image in sr_images :
        sr_path = join(args.sr, sr_image)
        correct_path = sr_image.replace('_wavelet_x', '').replace('.npy', '')
        correct_path = correct_path[:-1] + '.npy'
        hr_path = join(args.hr, correct_path)

        sr = load(sr_path)[:,:,0].round()
        hr = load(hr_path)

        h_sr, w_sr = sr.shape
        h_hr, w_hr = hr.shape

        h_diff = h_sr - h_hr
        w_diff = w_sr - w_hr

        sr = sr[:-h_diff, :-w_diff]

        all_psnr.append(compute_psnr(hr, sr, 16))
        all_ssim.append(compute_ssim(hr, sr, 16))

    all_psnr = array(all_psnr)
    all_ssim = array(all_ssim)

    print("Mean psnr : " + str(np_mean(all_psnr)))
    print("Mean ssim : " + str(np_mean(all_ssim)))