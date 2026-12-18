from argparse   import ArgumentParser
from shlex      import split
from subprocess import run

import os


parser = ArgumentParser()
parser.add_argument("--print", action="store_true", help="only print the commands instead of running them")
args = parser.parse_args()

# A class to plan a sequential series of function calls
class Exps:
	def __init__(self, exps):
		self.exps = exps  # List of exps, each exp being represented as tuple(names, cmds) which represent name and cmd parts to join.

	def __or__(self, other):
		return Exps(self.exps + other.exps)

	def __mul__(self, other):
		return Exps([(name1 + name2, cmd1 + cmd2) for name1, cmd1 in self.exps for name2, cmd2 in other.exps])

	def get_exps(self):
		""" Returns an iterator over list of pairs (name, cmd). """
		for names, cmds in self.exps:
			name = "-".join(filter(None, names))
			cmd = " ".join(filter(None, cmds))
			yield name, cmd

	def run(self):
		for i, (name, cmd) in enumerate(self.get_exps(), start=1):
			print(f"[{i:{len(str(len(self.exps)))}}/{len(self.exps)}] {name}:\t{cmd}")
			if not args.print:
				env = os.environ.copy()
				env.update(OPENAI_LOGDIR=f"logs/{name}")
				run(split(cmd), check=True, env=env)


def exp(name="", cmd=""):
	return Exps([([name], [cmd])])


single_empty_exp = exp()  # A single exp with no arguments nor name
empty_exps = Exps([])  # An empty list of experiments


def ors(exps):
	res = empty_exps
	for exp in exps:
		res = res | exp
	return res


# Function preparing all scripts parameters for the right training or testing / sampling function call
def base_exp(j=1, conditional=True, max_training_steps=155000, resume_step=None, num_channels=64, num_res_blocks=2, channel_mult=None, channel_mults=None, num_samples=None, sample=None, diffusion_steps=None, normalization='all', train_noise_schedule="uniform", sample_noise_schedule="uniform", other_exps=single_empty_exp, dataset="cifar", wavelet='haar', border_condition='periodic', debug=False, batch_size=32):
	""" Builds a base experiment with all the standard flags.
	:param j: scale for wavelet generations of training, or maximum scale for sampling
	:param conditional: whether to predict low or high-frequencies for training, and whether to predict low-frequencies or use those of the test set for sampling
	:param sample: None for training a new mmodel, True to test or get samples with a pretrained model
	:param diffusion_steps, noise_schedule: parameters for the discretization of diffusion
	:param other_exps: other experiments with additional exps
	"""
	base_exps = []

	for other_name, other_cmd in other_exps.get_exps():
		# Name creation (except for special flags) for log directory name
		def get_name(j, conditional, cmult):
			""" Builds the standard name for the given scale and sconditionality. """
			name = f"{dataset}-{wavelet}-{border_condition}-{j}-{normalization}"
			name = f"{name}-{train_noise_schedule}"
			if cmult is not None:
				name = f"{name}-cmult{''.join(str(c) for c in cmult)}"
			if other_name != "":
				name = f"{name}-{other_name}"
			return name
		name = get_name(j, conditional, "".join(str(c) for c in channel_mult))

		# Here we check if there already is a pretrained model in the previous log directory name created
		def get_model_path(name, ema, step):
			""" Returns the model path (ema or not) for a given experiment name and step. """
			assert " "not in name
			return f"logs/{name}/{'ema_0.9999_' if ema else 'model_'}{step:07d}.pt"

		# List of scales: [0], [j], [1..J], or [1..J, J]
		if sample is None:
			scales = [j]
			conditionals = [conditional]
		else:
			if j==0:
				scales = list([j])+ ([] if conditional else [j])
				conditionals = [True] * j + ([] if conditional else [False])
			else:
				scales = list(range(1, j + 1)) + ([] if conditional else [j])
				conditionals = [True] * j + ([] if conditional else [False])
		# Flags determination.
		def f(flag):
			""" Replicate a flag if we use several models. """
			if sample is None:
				return flag  # Training, nothing to do
			else:
				# Sampling, replicate flag j[+1] times
				print("len(scales)",len(scales))
				flags = [flag] * len(scales)
				return " ".join(str(f) for f in flags)

		# Patch sizes for each j scale
		# i.e : here, the final (0) patch size is 128x128
		# for a x2 upscaling (1 -> 0) we denoised 64x64 patch (1) that are upscaled to 128x128 patch (0) after inverse wavelet decomposition
		if wavelet == 'haar' :
			if border_condition == 'periodic' :
				sizes = {0: 128, 1: 64, 2: 32, 3: 16, 4: 8, 5: 4, 6: 2}
		elif wavelet == 'db4' :
			if border_condition == 'periodic' :
				sizes = {0 : 32, 1: 64, 2: 32, 3: 19 , 4: 11, 5: 7, 6: 5}
		size = " ".join(str(sizes[i]) for i in scales)
		# print("size",size)
		flags = f"--large_size {size} --num_channels {f(num_channels)} --num_res_blocks {f(num_res_blocks)} --wavelet {wavelet} --border_condition {border_condition} --normalization {normalization}"
		# print("flags",flags)
		# Channel multiplication for Diffusion UNet optimization
		if channel_mult is not None:
			if channel_mults is None:
				long_channel_mults = [channel_mult] * len(scales)
			else:
				long_channel_mults = channel_mults + [channel_mult]
			short_channel_mults = [long_channel_mults[i][scales[i]:] for i in range(len(scales))]
			if int(scales[0]) == 5 :
				short_channel_mults = ['2']
			elif int(scales[0]) == 6 :
				short_channel_mults = ['1']
			flags = f"{flags} --channel_mult {' '.join(','.join(str(c) for c in channel_mult) for channel_mult in short_channel_mults)}"
		flags = f"{flags} --noise_schedule {f(train_noise_schedule if sample is None else sample_noise_schedule)} --batch_size {batch_size}"

		# Hyperparameters instanciation (lr, training_step) and logs / prints frequency
		if sample is None:
			# Train-specific flags
			flags = f"{flags} --lr 1e-4 --save_interval 5000 --log_interval 2500 "
			if max_training_steps is not None:
				flags = f"{flags} --max_training_steps {max_training_steps}"
			if resume_step is not None:
				flags = f"{flags} --resume_checkpoint {get_model_path(name, ema=False, step=resume_step)}"
		else:
			# Sample-specific flags, determine model path and create new sampling name.
			if not isinstance(sample, str):
				sample = " ".join(get_model_path(get_name(scale, cond, cmult), ema=True, step=max_training_steps) for scale, cond, cmult in zip(scales, conditionals, long_channel_mults))
			if num_samples is None :
				flags = f"{flags} --model_path {sample} --diffusion_steps {f(diffusion_steps)} --final_size {sizes[0]}"
			else :
				flags = f"{flags} --model_path {sample} --num_samples {num_samples} --diffusion_steps {f(diffusion_steps)} --final_size {sizes[0]}"
			name = f"{name}-sample{max_training_steps}-{sample_noise_schedule}{diffusion_steps}"

		# Data path and flags.
		if dataset == "sentinel" :
			if normalization == "all" :
				#data = f"C:/Users/theo.voillemin/Pictures/BasesDeDonnees/Sentinel2_WL"
				#data = f"/media/HDD1/Donnees_PIV_2D/vitesse_2D_devis/data/"
				# data = f"/media/HDD1/Donnees_PIV_2D/vitesse_2D_devis_Gen/composante_UV512/3/train_pxw/0/"
				data = f"/media/HDD1/Donnees_PIV_2D/AllDatas/Alldatas_BCperiodic/MSGM_iclr_data/smoothing_2/Train_less_data/train_data/"
				# data = f"/media/HDD1/Donnees_PIV_2D/AllDatas/Alldatas_BCperiodic/New_data_set_train_test/Data_train/4/train_std_pxw/0/"
				#data = f"/media/HDD2/Programmations/Sentinel2_WL/Sentinel2_WL/"
			elif normalization == "patch" :
				data = f"C:/Users/theo.voillemin/Pictures/BasesDeDonnees/Sentinel2"
			# data = f"{data}/{'train' if sample is None else 'test'}"

		c = " ".join(str(int(c)) for c in conditionals)
		flags = f"{flags} --j {j} --conditional {c}"

		# Script with data-specific flags.
		if sample is None :
			script = f"train.py --data_dir {data}"
		else:
			if num_samples is None :
				script = f"sample.py"
			script = f"{script} --wavelet_dir {data}"
			if conditional:
				script = f"{script} --base_samples {data}"
			else:
				script = f"{script} --base_samples {data}"

		cmd = f"python {script} {flags} {other_cmd}"

		base_exps.append(exp(name=name, cmd=cmd))

	return ors(base_exps)


exps = empty_exps

# Comment or uncomment the lines.
exps |= ors(base_exp(dataset="sentinel", wavelet="db4", border_condition="periodic", j=j-1, conditional=False, normalization='all', channel_mult="12244", batch_size=20 if j == 1 else 8, max_training_steps=1000000) for j in range(1, 2))
#exps |= ors(base_exp(dataset="sentinel", wavelet="db4", border_condition="periodic", normalization='all', j=0, conditional=False, channel_mult="12244", batch_size=16, sample=True, diffusion_steps=diffusion_steps) for diffusion_steps in [2**i for i in range(4,5)])
# exps |= ors(base_exp(dataset="sentinel", wavelet="haar", border_condition="periodic", j=j, conditional=True, channel_mult="12244", batch_size=4, sample=True, num_samples=300, diffusion_steps=0) for j in range(1, 3))

exps.run()
