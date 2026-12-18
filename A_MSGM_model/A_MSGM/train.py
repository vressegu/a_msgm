from argparse                  import ArgumentParser
from json                      import dump
from numpy                     import array

from data.wavelet_dataset      import load_data_wavelet
from model.logger              import configure, get_dir, log
from model.model_instantiation import add_dict_to_argparser, args_to_dict, create_model_and_diffusion, model_and_diffusion_defaults
from model.training            import TrainLoop
from utils.dist_utils          import get_device, setup_dist


def create_argparser():
    defaults = dict(
        data_dir="",
        schedule_sampler="uniform",
        lr=1e-4,
        weight_decay=0.0,
        lr_anneal_steps=0,
        max_training_steps=500000,
        batch_size=1,
        microbatch=-1,  # -1 disables microbatches
        ema_rate="0.9999",  # comma-separated list of EMA values
        log_interval=10,
        save_interval=10000,
        resume_checkpoint="",
    )
    defaults.update(model_and_diffusion_defaults())
    parser = ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


def wavelet_trainer() :
	args = create_argparser().parse_args()

	setup_dist()
	configure()

	device = get_device()

	# Save script parameters
	with open(f"{get_dir()}/args.json", "w") as f :
		dump(args.__dict__, f, indent=2)

	# Model instanciation
	log("Creating model and diffusion")
	model, diffusion = create_model_and_diffusion(**args_to_dict(args, model_and_diffusion_defaults().keys()))
	
	model.to(device)

	# DataLoader
	log("Creating wavelet DataLoader")
	print(args.large_size)
	data = load_data_wavelet(
		data_dir=args.data_dir,
		batch_size=args.batch_size,
		crop_size = array([args.large_size, args.large_size]),
		j=args.j,
		conditional=args.conditional,
		wavelet=args.wavelet,
		border_condition=args.border_condition,
		normalization=args.normalization
	)

	# Training loop
	log("Training")
	TrainLoop(
		model=model,
		diffusion=diffusion,
		data=data,
		batch_size=args.batch_size,
		microbatch=args.microbatch,
		lr=args.lr,
		ema_rate=args.ema_rate,
		log_interval=args.log_interval,
		save_interval=args.save_interval,
		resume_checkpoint=args.resume_checkpoint,
		schedule_sampler=diffusion.schedule,
		weight_decay=args.weight_decay,
		lr_anneal_steps=args.lr_anneal_steps,
		max_training_steps=args.max_training_steps,
	).run_loop()

if __name__ == "__main__" :
	wavelet_trainer()