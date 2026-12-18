"""
This code started out as a PyTorch port of Ho et al's diffusion models:
https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/diffusion_utils_2.py

Docstrings have been added, as well as DDIM sampling and a new collection of beta schedules.
"""

from enum     import auto, Enum
import time
from matplotlib import pyplot as plt
from numpy    import append, cumprod, log, sqrt
from numpy    import float64 as np_float64
from torch    import cat, exp, from_numpy, no_grad, randn, randn_like, tensor
from torch    import sqrt as th_sqrt
import torch

from model.nn_utils import mean_flat

#####
from model.MSPDE.Solve_MSPDE_for_train import Forward_SPDE
from model.MSPDE.Compute_ReverseSDE_video import Backward_SPDE
from model.loss_ssm import ssm
from model.MSPDE.Compute_latentsample import compute_LS




class ModelMeanType(Enum):
	"""
	Which type of output the model predicts.
	"""

	PREVIOUS_X = auto()  # the model predicts x_{t-1}
	START_X = auto()  # the model predicts x_0
	EPSILON = auto()  # the model predicts epsilon


class ModelVarType(Enum):
	"""
	What is used as the model's output variance.

	The LEARNED_RANGE option has been added to allow the model to predict
	values between FIXED_SMALL and FIXED_LARGE, making its job easier.
	"""

	LEARNED = auto()
	FIXED_SMALL = auto()
	FIXED_LARGE = auto()
	LEARNED_RANGE = auto()


class LossType(Enum):
	MSE = auto()  # use raw MSE loss (and KL when learning variances)
	RESCALED_MSE = (
		auto()
	)  # use raw MSE loss (with RESCALED_KL when learning variances)
	KL = auto()  # use the variational lower-bound
	RESCALED_KL = auto()  # like KL, but rescale to estimate the full VLB

	def is_vb(self):
		return self == LossType.KL or self == LossType.RESCALED_KL


class GaussianDiffusion:
	"""
	Utilities for training and sampling diffusion models.

	Ported directly from here, and then adapted over time to further experimentation.
	https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/diffusion_utils_2.py#L42

	:param schedule:
	:param num_diffusion_steps: None for training, integer for sampling
	:param model_mean_type: a ModelMeanType determining what the model outputs.
	:param model_var_type: a ModelVarType determining how variance is output.
	:param loss_type: a LossType determining the loss function to use.
	:param rescale_timesteps: if True, pass floating point timesteps into the
							  model so that they are always scaled like in the
							  original paper (0 to 1000).
	"""

	def __init__(
		self,
		*,
		schedule,
		num_diffusion_steps=-1,
		model_mean_type,
		model_var_type,
		loss_type,
		rescale_timesteps=False,
	):
		self.model_mean_type = model_mean_type
		self.model_var_type = model_var_type
		self.loss_type = loss_type
		self.rescale_timesteps = rescale_timesteps

		self.schedule = schedule
		self.final_time = self.schedule.final_time

		self.return_noise = False

		if num_diffusion_steps > 0:
			""" Sampling mode, compute discretization of time and all the related quantities (beta, alpha).
			This probably can be simplified greatly, and could be cleaned a bit by staying with PyTorch tensors (on GPU)
			instead of numpy arrays. """
			self.num_timesteps = num_diffusion_steps

			# self.discrete_times = self.schedule.discretize_t(self.num_timesteps, device=None)  # (N,) CPU float tensor
			# print("discrete_times : ")
			# print(self.discrete_times)
			# self.discrete_times = self.schedule.discretize_t(self.num_timesteps, device=None)  # (N,) CPU float tensor
			# print("discrete_times : ")
			# print(self.discrete_times)
			self.discrete_times = self.schedule.discretize_t(self.num_timesteps, device=None)  # (N,) CPU float tensor
			# print("discrete_times : \n")
			# print(self.discrete_times)
			# print(self.discrete_times.shape)
			discrete_times_extended = cat((self.discrete_times.new_zeros((1,)), self.discrete_times))  # (N + 1,)
			# print("discrete_times_extended: \n")
			# print(discrete_times_extended)
			# print(discrete_times_extended.shape)
			self.dttt= discrete_times_extended[1:] - discrete_times_extended[:-1]
			# print("dttt : \n")
			# print(self.dttt ,"\n")
			# print(self.dttt.shape)
		 
		elif num_diffusion_steps == 0 :
			self.return_noise = True


	def _extract_into_tensor(self, arr, timesteps, broadcast_shape):
		"""
		Extract values from a 1-D numpy array for a batch of indices.

		:param arr: the 1-D numpy array.
		:param timesteps: a tensor of indices into the array to extract.
		:param broadcast_shape: a larger shape of K dimensions with the batch
								dimension equal to the length of timesteps.
		:return: a tensor of shape [batch_size, 1, ...] where the shape has K dims.
		"""
		res = from_numpy(arr).to(device=timesteps.device)[timesteps].float()
		while len(res.shape) < len(broadcast_shape):
			res = res[..., None]
		return res.expand(broadcast_shape)


	 


	def _scale_timesteps(self, t):
		""" Scale a continuous time t in [0, T] for inputting it to the model, to roughly [0, 1000]. """
		if self.rescale_timesteps:
			return t * (1000.0 / self.final_time)
			# return t * (1000.0 / 5.0)  # When T=5, t is in [0, 1000] (the mapping cannot depend on T).
		return t

	
	def p_sample_loop_progressive(
		self,
		batch,
		r_gen,
		model,
		shape,
		noise=None,
		clip_denoised=True,
		denoised_fn=None,
		model_kwargs=None,
		device=None
	):
		"""
		Generate samples from the model and yield intermediate samples from
		each timestep of diffusion.

		Arguments are the same as p_sample_loop().
		Returns a generator over dicts, where each dict is the return value of
		p_sample().
		"""
	 
		if device is None:
			device = next(model.parameters()).device
		assert isinstance(shape, (tuple, list))
		 
	 

		q_0=compute_LS(batch,r_gen,device).float() 
		# print("q_0 =",q_0.shape )

		img=q_0.clone() 
		# print("img =",img.shape )
		if not self.return_noise :
			indices = list(range(self.num_timesteps))[::-1]
			t = tensor([indices] * shape[0], device=device)
			# print("t",t.shape)
			continuous_t = self.discrete_times.to(t.device)[t]
			# print("continuous_t",continuous_t)
			scale_time=self._scale_timesteps(continuous_t)
			# print("premiers temps:", scale_time[0, :5])
			# print("derniers temps:",scale_time[0, -5:])
			# print("scale_time",scale_time)
			# reversed_sde=Backward_SPDE(  img, continuous_t, scale_time,indices,  self.final_time, device)
			reversed_sde=Backward_SPDE( self.dttt,  img, continuous_t, scale_time,indices,  self.final_time, device)
			out =reversed_sde.run_sample_loop(model,model_kwargs)
			yield out
			img = out 
				 
		else :
			yield img

	def p_sample_loop(
		self,
		batch,
		r_gen,
		model,
		shape,
		noise=None,
		clip_denoised=True,
		denoised_fn=None,
		model_kwargs=None,
		device=None
	):
		""" 
		Generate samples from the model.

		:param model: the model module.
		:param shape: the shape of the samples, (N, C, H, W).
		:param noise: if specified, the noise from the encoder to sample.
					  Should be of the same shape as `shape`.
		:param clip_denoised: if True, clip x_start predictions to [-1, 1].
		:param denoised_fn: if not None, a function which applies to the
			x_start prediction before it is used to sample.
		:param model_kwargs: if not None, a dict of extra keyword arguments to
			pass to the model. This can be used for conditioning.
		:param device: if specified, the device to create the samples on.
					   If not specified, use a model parameter's device.
		:param progress: if True, show a tqdm progress bar.
		:return: a non-differentiable batch of samples.
		"""
		final = None
	 
		for sample in self.p_sample_loop_progressive(
			batch,
			r_gen,
			model,
			shape,
			noise=noise,
			clip_denoised=clip_denoised,
			denoised_fn=denoised_fn,
			model_kwargs=model_kwargs,
			device=device
		):
			final = sample

		if not self.return_noise :
			# return final["sample"]
			return final 
		else :
			return final


 


	def training_losses(self, model, x_start, t, rand_adv,
				 var_laplacian_h, model_kwargs=None, noise=None):
		"""
		Compute training losses for a single timestep.

		:param model: the model to evaluate loss on.
		:param x_start: the [N x C x ...] tensor of inputs.
		:param t: a batch of continuous times in [0, T].
		:param model_kwargs: if not None, a dict of extra keyword arguments to
			pass to the model. This can be used for conditioning.
		:param noise: if specified, the specific Gaussian noise to try to remove.
		:return: a dict with the key "loss" containing a tensor of shape [N].
				 Some mean or variance settings may also have other keys.
		"""
	 
		if model_kwargs is None:
			model_kwargs = {}
 
		F_mspde=Forward_SPDE(x_start,t, rand_adv, var_laplacian_h) 
		x_t =F_mspde.run_sample_step()
		terms = {}
		x_t.requires_grad_(True)
		x_t=x_t.to(t.device)
		model_output = model(x_t, self._scale_timesteps(t), **model_kwargs)
		terms["loss"]=ssm(model_output,x_t ,model_output.device,rand_adv,F_mspde.a1, training=True)
		
		return terms
	




































 