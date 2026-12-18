"""
Generate a large batch of image samples from a model and save them as a large
numpy array. This can be used to produce samples for FID evaluation.
"""
from argparse                  import ArgumentParser
import os
from time import time
from blobfile                  import BlobFile
from cv2                       import imwrite
from math                      import ceil
from matplotlib import pyplot as plt
from numpy                     import array, clip, concatenate, cos, divide, load, pi, reshape, rot90, save, stack, transpose, zeros
from numpy                     import max as np_max
from numpy                     import min as np_min
from numpy                     import float32 as np_float32
from numpy                     import uint16 as np_uint16
from os                        import listdir
from os.path                   import join
import numpy
from pywt                      import dwt2, wavedec2
from torch                     import cat, from_numpy, randint, randn_like, zeros_like
from torch                     import int32 as t_int32
import torch
from torch.distributed         import all_gather, barrier, get_rank, get_world_size

from data.wavelet_dataset      import get_wavelet_stats, load_data_wavelet, wavelet_to_image,load_gen_norm_data
from model.logger              import configure, get_dir, log
from model.utils               import load_state_dict
from utils.dist_utils          import get_device
from utils.test_utils          import create_all_windows
from model.model_instantiation import args_to_dict, create_model_and_diffusion, model_and_diffusion_defaults, str2bool
import numpy as np
from create_mkdir_or_not import create_mkdir_or_not

def main():
    args = parse_args()
    print(args)

    """ 
    --j defines the maximum scale J, we expect J conditional model plus either base_sample or
    an unconditional J+1-th model to predict low frequencies at scale J.
    """

    num_models = args.j + (args.base_samples == "")
    #setup_dist()
    configure()
    upscale_factor = 2**args.j


    log(f"creating {num_models} models and diffusions...")
    models, diffusions = [], []
    # Get pre-trained models for each upscaling step
    if num_models>0:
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
    else:
        j=num_models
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
         


   

    learned_norm_data(args.base_samples)
    log("sampling...")
   
        
    model_kwargs = {}

    model_kwargs = {k: v.to(get_device()) for k, v in model_kwargs.items()}

    sample_fn = (
                    diffusions[j].p_sample_loop
                )
                # out_channels = 3
    out_channels = 1
    #out_channels = 1

    shape = (args.batch_size, out_channels, args.large_size[j], args.large_size[j])
    # for k in range(1,2):
    for k in range(1250):
            #out_channels = 1
        # shape = (args.batch_size, out_channels, args.large_size[j], args.large_size[j])

        # crop_size = array([args.large_size, args.large_size])
        r_gen=load_gen_norm_data(data_dir=args.base_samples+ "/gen_norm_data/", batch_size=args.batch_size,   deterministic=False, training=True)
        r_gen = next( r_gen)
        # print("r_gen",r_gen.shape,r_gen)


        data = load_data_wavelet(
            data_dir=args.base_samples,
            batch_size=args.batch_size,
            crop_size = array([args.large_size, args.large_size]),
            j=args.j,
            conditional=args.conditional,
            wavelet=args.wavelet,
            border_condition=args.border_condition,
            normalization=args.normalization
        )
        batch, cond = next( data)
        print("batch",batch[0].shape)
 
        sample = sample_fn(batch,r_gen,
                        models[j],
                        shape,
                        clip_denoised=False,
                        model_kwargs=model_kwargs,
                    )
        # print("sample",sample.shape, k)
                
        # chemin="/media/HDD1/Donnees_PIV_2D/AllDatas/Alldatas_BCperiodic/Train_data_sgm/1/stats/"
        # Mean, Std=load_stat(chemin)
        # print("mean",Mean.shape, "std", Std.shape)
        # sampler    = sample.cpu()   + Mean 
        # sampler    = sample.cpu() * Std + Mean 



        output_path  = join(get_dir(),' sample_norm')
        
        # save(output_path ,  sample.cpu().numpy() )
        for i in range(args.batch_size):
            save(output_path+'_'+str(i)+'_'+str(k ) ,  sample[i].cpu().numpy() )
            # save(get_dir()+'/sample_r_'+str(i) ,  sampler[i].cpu().numpy() )
            # out_npy=sample[i].squeeze(0) 
            # out_npy_r=sampler[i].squeeze(0) 
            
            

            # # imwrite(output_path+'.png', out_npy)
            # plt.imsave(output_path +'_'+str(i)+ "_u_img "+str(i)+'.jpg', out_npy[0].cpu().numpy(),vmin=-6,vmax=6)
            # plt.imsave(output_path +'_'+str(i)+ "_ur_img "+str(i)+'.jpg', out_npy_r[0].cpu().numpy(),vmin=-9,vmax=15)
            # plt.imsave(output_path +'_'+str(i)+ "_vr_img "+str(i)+'.jpg', out_npy_r[1].cpu().numpy(),vmin=-8,vmax=12)
            # plt.imsave(output_path +'_'+str(i)+ "_v_img "+str(i)+'.jpg', out_npy[1].cpu().numpy(),vmin=-4,vmax=4)

        

    barrier()
    log("sampling complete")

def learned_norm_data(chemin):
    All_datas=[] 
    print("chemin",chemin)
    chemin_save_rgen=chemin+"/gen_norm_data/"
    chemin_save_r=chemin+"/norm_data/"
    create_mkdir_or_not([chemin_save_rgen, chemin_save_r])
    
    if not os.listdir(chemin_save_rgen):
    # if not os.path.exists(chemin_save_rgen):
 
        for file_name in os.listdir(chemin):
            if file_name.endswith('.npy'):
                file_path = os.path.join(chemin, file_name)
                data=numpy.load(file_path,allow_pickle=True)
                # print("data",data.shape)
                All_datas.append(data[0])
        All_datas=stack(All_datas, axis=0)
        r_T = torch.linalg.norm(from_numpy(All_datas).view(All_datas.shape[0], -1), dim=1 )
        r = gen_radial_distribution(All_datas.shape[0],r_T )
        for i in range(All_datas.shape[0]):

            np.save(chemin_save_rgen + 'gen_r_' + str(i)+'.npy', r[i])
            np.save(chemin_save_r + 'r_' + str(i)+'.npy', r_T[i])
    
    # return  r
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
def load_stat(chemin):
    # data_mean_pxw=[] 
    # data_mean_rotpxw =[]
    # data_std_pxw=[] 
    # data_std_rotpxw =[]
    for file_name in os.listdir(chemin):
        if file_name == 'global_mean_pxw.npy':
            file_path = os.path.join(chemin, file_name)
            data_mean_pxw=numpy.load(file_path,allow_pickle=True)
        elif file_name == 'global_std_pxw.npy':
            file_path = os.path.join(chemin, file_name)
            data_std_pxw=numpy.load(file_path,allow_pickle=True)
        elif file_name == 'global_std_rotpxw.npy':
            file_path = os.path.join(chemin, file_name)
            data_std_rotpxw=numpy.load(file_path,allow_pickle=True)
        elif file_name == 'global_mean_rotpxw.npy':
            file_path = os.path.join(chemin, file_name)
            data_mean_rotpxw=numpy.load(file_path,allow_pickle=True)
    # Mean=numpy.array([data_mean_pxw[0] ,data_mean_pxw[1],data_mean_rotpxw ])
    # Std=numpy.array([data_std_pxw[0] ,data_std_pxw[1],data_std_rotpxw ])

    Mean=data_mean_pxw
    Std=data_std_pxw
    return  Mean, Std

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