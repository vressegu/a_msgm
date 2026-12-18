"""
Generate a large batch of image samples from a model and save them as a large
numpy array. This can be used to produce samples for FID evaluation.
"""
from argparse                  import ArgumentParser
from blobfile                  import BlobFile
from cv2                       import imwrite
from math                      import ceil
from numpy                     import array, clip, concatenate, cos, divide, load, log2, pi, polyfit, reshape, rot90, save, size, stack, transpose, zeros
from numpy                     import max as np_max
from numpy                     import min as np_min
from numpy                     import float32 as np_float32
from numpy                     import uint16 as np_uint16
from os                        import listdir
from os.path                   import join
from pywt                      import dwt2, wavedec2
from torch                     import cat, from_numpy, randint, zeros_like
from torch                     import int32 as t_int32
from torch.distributed         import all_gather, barrier, get_rank, get_world_size

from data.utils                import get_gammas
from data.wavelet_dataset      import get_wavelet_stats, load_data_wavelet, wavelet_to_image
from model.logger              import configure, get_dir, log
from model.utils               import load_state_dict
from utils.dist_utils          import get_device, setup_dist
from utils.test_utils          import create_all_windows
from model.model_instantiation import args_to_dict, create_model_and_diffusion, model_and_diffusion_defaults, str2bool


def main():
    args = parse_args()
    print(args)

    """ 
    --j defines the maximum scale J, we expect J conditional model plus either base_sample or
    an unconditional J+1-th model to predict low frequencies at scale J.
    """

    num_models = args.j + (args.base_samples == "")
    setup_dist()
    configure()
    upscale_factor = 2**args.j


    log(f"creating {num_models} models and diffusions...")
    models, diffusions = [], []
    # Get pre-trained models for each upscaling step
    for j in range(num_models):
        model, diffusion = create_model_and_diffusion(
            **args_to_dict(args, model_and_diffusion_defaults().keys(), j=j)
        )
        model.load_state_dict(
            load_state_dict(args.model_path[j], map_location="cpu")
        )
        model.to(get_device())
        model.eval()

        models.append(model)
        diffusions.append(diffusion)


    # Get data file path to read approximation of each data as first conditionnal low frequential image
    if args.normalization == "all" :
        path_to_data = join(args.base_samples, str(args.j))
        filelist = [join(path_to_data, f) for f in listdir(path_to_data) if 'norm.npy' in f]
    elif args.normalization == "patch" :
        path_to_data = join(args.base_samples, 'hr')
        filelist = [join(path_to_data, f) for f in listdir(path_to_data) if '.npy' in f]

    # Get means and stds of our dataset at each upscaling step
    means, stds = [], []
    for j in range(1, args.j + 1):
        mean, std = get_wavelet_stats(j, args.wavelet, args.border_condition, args.normalization)
        means.append(mean)
        stds.append(std)

    # Get windowing function for each upscaling step to avoid patch imperfection
    # Possible windows : 'hann', 'bartlett' and 'triangular'
    w_center, w_up, w_right, w_down, w_left, w_up_left, w_up_right, w_down_right, w_down_left = create_all_windows(args.large_size, 'hann')


    log("sampling...")
    for imname in filelist :

        print("Start upscaling : " + imname)

        # Load and normalize data
        if args.normalization == "all" :
            imdata = from_numpy(load(imname)).float().to(get_device())
            imdata -= from_numpy(means[-1][:, None, None]).to(get_device())
            imdata /= from_numpy(stds[-1][:, None, None]).to(get_device())

        elif args.normalization == "patch" :
            imdata = load(imname)[None, :, :]

        # Get approximatin as first conditionnal low frequential image for first iteration
        base_sample = imdata[0:1]
        low_freq_im = base_sample[None, :, :, :]

        if args.normalization == 'patch':
                tile_f = args.large_size[0]*2
                tile_overlap_f = tile_f // 2
                stride_f = tile_f - tile_overlap_f
                lr_H_f, lr_W_f = low_freq_im.shape[-2:]
                h_idx_list_f = list(range(0, lr_H_f-tile_f, stride_f)) + [lr_H_f-tile_f]
                w_idx_list_f = list(range(0, lr_W_f-tile_f, stride_f)) + [lr_W_f-tile_f]
                alpha_coeffs = zeros((len(h_idx_list_f), len(w_idx_list_f)))
                beta_coeffs  = zeros((len(h_idx_list_f), len(w_idx_list_f))) 

                idx_list_f = []

                for h_idx in h_idx_list_f:
                    for w_idx in w_idx_list_f :
                        idx_list_f.append((h_idx, w_idx))

        # Iteration over each x2 upscaling step and pre-train model
        for j in range(num_models - 1, -1, -1):  # j ranges from J [- 1] to 0

            # We cut our approximation (or previous upscaled image) into overlapping patches
            tile = args.large_size[j]

            tile_overlap = tile // 2

            stride = tile - tile_overlap

            lr_H, lr_W = low_freq_im.shape[-2:]
            if args.normalization == 'patch' and j == num_models - 1:
                lr_H = lr_H // upscale_factor
                lr_W = lr_W // upscale_factor

            h_idx_list = list(range(0, lr_H-tile, stride)) + [lr_H-tile]
            w_idx_list = list(range(0, lr_W-tile, stride)) + [lr_W-tile]

            h_idx_min = h_idx_list[0]
            h_idx_max = h_idx_list[-1]
            w_idx_min = w_idx_list[0]
            w_idx_max = w_idx_list[-1]

            # We create a list of patch indexes for easy batch processing
            idx_list = []

            for h_idx in h_idx_list:
                for w_idx in w_idx_list :
                    idx_list.append((h_idx, w_idx))

            n_idx = len(idx_list)

            n_calc = ceil(n_idx / args.batch_size)

            # We prepare our next approximation as conditionnal image for the next step
            # We already get the downscaled image with the upscaled image at the previous 2x upscaling step
            next_low_freq             = zeros((1, 4, lr_H, lr_W))
            if args.normalization == 'all' :
                next_low_freq[:, 0, :, :] = low_freq_im.cpu().numpy() * stds[-1][0, None, None] + means[-1][0, None, None]

            # For each batch of patch indexes
            for i in range(n_calc) :

                # Set conditionnal data with the upscaled image at the previous 2x upscaling step
                conditional = []

                
                if args.normalization == 'patch' and j == num_models-1 :
                    for idx in idx_list_f[i*args.batch_size:(i+1)*args.batch_size] :
                        patch = imdata[0, idx[0]:idx[0]+tile_f, idx[1]:idx[1]+tile_f]
                        wavelet_coeffs = wavedec2(patch, args.wavelet, mode=args.border_condition)[1:]

                        gammas, x = get_gammas(wavelet_coeffs)

                        a, b = polyfit(x, log2(gammas+0.00000001), 1)

                        alpha_coeff = 2**(-(a/2))
                        beta_coeff  = 2**((b + (size(x)*a))/2)

                        alpha_coeffs[ceil(idx[0]/stride_f), ceil(idx[1]/stride_f)] = alpha_coeff
                        beta_coeffs[ceil(idx[0]/stride_f), ceil(idx[1]/stride_f)] = beta_coeff
    
                        patchN = patch / beta_coeff
                        resultN = dwt2(patchN, args.wavelet, mode=args.border_condition)

                        for _ in range(args.j-1) :
                            patchN = resultN[0] / alpha_coeff
                            resultN = dwt2(patchN, args.wavelet, mode=args.border_condition)

                        resultN = resultN[0]
                        resultN -= means[-1][0, None, None]
                        resultN /= stds[-1][0, None, None]

                        next_low_freq[:, 0, idx[0]//upscale_factor:idx[0]//upscale_factor+tile, idx[1]//upscale_factor:idx[1]//upscale_factor+tile] = resultN[None, None, :, :] * stds[-1][0, None, None] + means[-1][0, None, None]

                        conditional.append(from_numpy(resultN[None, None, :, :]).float().to(get_device()))
                else :
                    for idx in idx_list[i*args.batch_size:(i+1)*args.batch_size] :
                        conditional.append(low_freq_im[..., idx[0]:(idx[0]+tile), idx[1]:(idx[1]+tile)])

                conditional = cat(conditional, dim=0)
                batch_size = conditional.shape[0]

                model_kwargs = dict(conditional=conditional)

                model_kwargs = {k: v.to(get_device()) for k, v in model_kwargs.items()}


                # Apply diffuson model for the current x2 upscaling step
                # Start with 3 gaussian noise (one for each wavelet decomposition)
                # Return the 3 denoised wavelet coefficients
                sample_fn = (
                    diffusions[j].p_sample_loop
                )
                out_channels = 3
                shape = (batch_size, out_channels, args.large_size[j], args.large_size[j])
                sample = sample_fn(
                    models[j],
                    shape,
                    clip_denoised=False,
                    model_kwargs=model_kwargs,
                )

                # We concatenate the 3 denoised wavelet coefficient with the previously calculated approximation
                white_wavelet_coeffs = cat((model_kwargs["conditional"], sample), dim=1)  # (B, 4, h, w)
                # We get apply the right windowing function to avoid patches imperfection
                for k, idx in enumerate(idx_list[i*args.batch_size:(i+1)*args.batch_size]) :
                    if idx[0] == h_idx_min :
                        if idx[1] == w_idx_min :
                            window = w_up_left[j]
                        elif idx[1] == w_idx_max :
                            window = w_up_right[j]
                        else :
                            window = w_up[j]
                    elif idx[0] == h_idx_max :
                        if idx[1] == w_idx_min :
                            window = w_down_left[j]
                        elif idx[1] == w_idx_max :
                            window = w_down_right[j]
                        else :
                            window = w_down[j]
                    else :
                        if idx[1] == w_idx_min :
                            window = w_left[j]
                        elif idx[1] == w_idx_max :
                            window = w_right[j]
                        else :
                            window = w_center[j]
                    next_low_freq[:, 1:, idx[0]:(idx[0]+tile), idx[1]:(idx[1]+tile)] = next_low_freq[:, 1:, idx[0]:(idx[0]+tile), idx[1]:(idx[1]+tile)] + ((white_wavelet_coeffs[k, 1:, :, :]).cpu().numpy()  * stds[j][1:, None, None] + means[j][1:, None, None]) * alpha_coeffs[ceil(idx[0]/stride), ceil(idx[1]/stride)] * window
            # All patches are denoised and windowed together
            # We calculate the inverse wavelet decomposition to calculate the 2x upscaled image (final image or new approximation for next 2x upscaling step)
            print(alpha_coeffs)
            print(beta_coeffs)
            next_low_freq    = from_numpy(next_low_freq).to(get_device())
            next_low_freq_im = wavelet_to_image(next_low_freq.cpu().numpy(), num_models, first=(j == num_models - 1), last=(j == 0), normalization=args.normalization)
            next_low_freq_im = from_numpy(next_low_freq_im).to(get_device())

            # If there is other 2x upscaling step :
            if j > 0:
                # Prepare low-freq for next model.
                low_freq_im = ((next_low_freq_im[:, None, :, :] - from_numpy(means[j - 1][0, None, None]).to(get_device())) / from_numpy(stds[j - 1][0, None, None]).to(get_device())).float()
                output_path_temp = join(get_dir(),
                                 imname.split('\\')[-1].split('norm.npy')[0] + 'wavelet_w_temp')
                save(output_path_temp, next_low_freq_im.cpu().numpy())
            # If upscaling is over :
            else:
                if args.normalization == 'patch' :
                    for i, h_idx in enumerate(h_idx_list) :
                        for j, w_idx in enumerate(w_idx_list) :
                            next_low_freq_im[:, h_idx:h_idx+tile, w_idx:w_idx+tile] = next_low_freq_im[:, h_idx:h_idx+tile, w_idx:w_idx+tile] * beta_coeffs[i, j]
                final_wavelet = next_low_freq.cpu().numpy()
                final_image   = next_low_freq_im.cpu().numpy()

        # We save the final calculated wavelet coefficients and final upscaled image :
        output_path_w = join(get_dir(),
                                 imname.split('\\')[-1].split('norm.npy')[0] + 'wavelet_w_final')
        save(output_path_w, final_wavelet)

        out_npy = transpose(final_image, (1,2,0))
        out_img = reshape(out_npy, (lr_H*2, lr_W*2))
        output_path = join(get_dir(),
                                 imname.split('\\')[-1].split('norm.npy')[0] + 'wavelet_x' + str(upscale_factor))
        save(output_path, out_npy)

        ma = np_max(out_img)

        imwrite(output_path+'.png', (out_npy/ma)*255.0)

    barrier()
    log("sampling complete")


def load_data_for_worker_wavelet(base_samples, batch_size, crop_size, j):
    """ Loads low frequencies at scale j for conditional generation. """
    data = load_data_wavelet(
            data_dir      = base_samples,
            batch_size    = batch_size,
            crop_size     = crop_size,
            j             = j,
            conditional   = True,
            training      = False,
            deterministic = True
        )
    return data


def parse_args():
    defaults = dict(
        clip_denoised=True,
        batch_size=16,
        use_ddim=False,
        base_samples="",  # numpy array for "super_res", folder of wavelet coefficients for "wavelet" (conditional generations)
        wavelet_dir="",  # same as base_samples but always needed for mean/std of dataset...
        final_size=32,
        wavelet="haar",
        border_condition="periodic",
        model_path="",
    )
    defaults.update(model_and_diffusion_defaults())
    parser = ArgumentParser()

    unique_args = ["small_size", "j", "batch_size", "base_samples", "class_cond",
                   "clip_denoised", "final_size", "wavelet_dir", "wavelet", "border_condition", "normalization"]

    for k, v in defaults.items():
        v_type = type(v)
        if v is None:
            v_type = str
        elif isinstance(v, bool):
            v_type = str2bool
        nargs = None if k in unique_args else '+'
        parser.add_argument(f"--{k}", default=v, type=v_type, nargs=nargs)

    return parser.parse_args()


if __name__ == "__main__":
    main()
