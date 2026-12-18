import os
import time

from blobfile                      import BlobFile, dirname, exists, join
from copy                          import deepcopy
from functools                     import partial
from numpy                         import sqrt as np_sqrt
from torch                         import save
import torch
from torch.cuda                    import is_available as is_cuda_available
from torch.distributed             import barrier, get_world_size, get_rank
from torch.nn.parallel.distributed import DistributedDataParallel as DDP
from torch.optim                   import AdamW

from model.logger   import dumpkvs, get_dir, info, log, logkv, logkv_mean, warn
from model.nn_utils import update_ema
from model.utils    import get_device, load_state_dict, sync_params, zero_grad


INITIAL_LOG_LOSS_SCALE = 20.0


def get_blob_logdir():
    return os.environ.get("DIFFUSION_BLOB_LOGDIR", get_dir())

def find_ema_checkpoint(main_checkpoint, step, rate):
    if main_checkpoint is None:
        return None
    filename = f"ema_{rate}_{step:06d}.pt"
    path = join(dirname(main_checkpoint), filename)
    if exists(path):
        return path
    return None
def find_resume_checkpoint():
	# TODO
	# On your infrastructure, you may want to override this to automatically
	# discover the latest checkpoint on your blob storage, etc.
	return None


def log_loss_dict(diffusion, ts, losses):
    for key, values in losses.items():
        logkv_mean(key, values.mean().item())
        # Log the quantiles (four quartiles, in particular).
        for sub_t, sub_loss in zip(ts.cpu().numpy(), values.detach().cpu().numpy()):
            # Not real quartiles (this requires knowledge of the ScheduleSampler) but we don't care.
            quartile = int(4 * sub_t / diffusion.final_time)
            logkv_mean(f"{key}_q{quartile}", sub_loss)


def parse_resume_step_from_filename(filename):
	split = filename.split("model")
	if len(split) < 2:
		return 0
	split1 = split[-1].split(".")[0].lstrip("_")
	try:
		return int(split1)
	except ValueError:
		return 0

def laplacian_h_boundaries(f, fc):
    return fc*(torch.cat([f[...,1,1:-1],f[...,-2,1:-1], f[...,1], f[...,-2]], dim=-1) -
               torch.cat([f[...,0,1:-1],f[...,-1,1:-1], f[...,0], f[...,-1]], dim=-1))


def laplacian_h_nobc(f):
    return (f[...,2:,1:-1] + f[...,:-2,1:-1] + f[...,1:-1,2:] + f[...,1:-1,:-2]
            - 4*f[...,1:-1,1:-1])


def laplacian_h(f, fc):
    delta_f = torch.zeros_like(f)
    delta_f[...,1:-1,1:-1] = laplacian_h_nobc(f)
    delta_f_bound = laplacian_h_boundaries(f, fc)
    nx, ny = f.shape[-2:]
    delta_f[...,0,1:-1] = delta_f_bound[...,:ny-2]
    delta_f[...,-1,1:-1] = delta_f_bound[...,ny-2:2*ny-4]
    delta_f[...,0] = delta_f_bound[...,2*ny-4:nx+2*ny-4]
    delta_f[...,-1] = delta_f_bound[...,nx+2*ny-4:2*nx+2*ny-4]
    return delta_f

def arakawa_adv(q, u, v): 
    fxp = (u[...,1:-1,1:] + u[...,2:,1:] + u[...,1:-1,:-1] + u[...,2:,:-1]) * \
          (q[...,1:-1,1:-1] + q[...,2:,1:-1]) + 0.5*( (u[...,1:-1,1:] + u[...,2:,1:])* \
          (q[...,1:-1,1:-1] + q[...,2:,2:]) + (u[...,1:-1,:-1] + u[...,2:,:-1])* \
          (q[...,1:-1,1:-1] + q[...,2:,:-2]) )
    fxm = (u[...,:-2,1:] + u[...,:-2,:-1] + u[...,1:-1,:-1] + u[...,1:-1,1:]) * \
          (q[...,1:-1,1:-1] + q[...,:-2,1:-1]) + 0.5*( (u[...,1:-1,1:] + u[...,:-2,1:])* \
          (q[...,1:-1,1:-1] + q[...,:-2,2:]) + (u[...,:-2,:-1] + u[...,1:-1,:-1])* \
          (q[...,1:-1,1:-1] + q[...,:-2,:-2]) )
    fyp = (v[...,:-1,2:] + v[...,:-1,1:-1] + v[...,1:,1:-1] + v[...,1:,2:]) * \
          (q[...,1:-1,1:-1] + q[...,1:-1,2:]) + 0.5*( (v[...,1:,1:-1] + v[...,1:,2:])* \
          (q[...,1:-1,1:-1] + q[...,2:,2:]) + (v[...,:-1,2:] + v[...,:-1,1:-1])* \
          (q[...,1:-1,1:-1] + q[...,:-2,2:]) )
    fym = (v[...,:-1,1:-1] + v[...,:-1,:-2] + v[...,1:,:-2] + v[...,1:,1:-1]) * \
          (q[...,1:-1,1:-1] + q[...,1:-1,:-2]) + 0.5*( (v[...,1:,1:-1] + v[...,1:,:-2])* \
          (q[...,1:-1,1:-1] + q[...,2:,:-2]) + (v[...,:-1,1:-1] + v[...,:-1,:-2])* \
          (q[...,1:-1,1:-1] + q[...,:-2,:-2]) )
    return -(fxp - fxm + fyp - fym)/12


class TrainLoop:
	def __init__(
		self,
		*,
		model,
		diffusion,
		data,
		batch_size,
		microbatch,
		lr,
		ema_rate,
		log_interval,
		save_interval,
		resume_checkpoint,
		schedule_sampler=None,
		weight_decay=0.0,
		lr_anneal_steps=0,
		max_training_steps=None,
	):
		self.model = model
		# info(str(model))
		self.diffusion = diffusion
		self.data = data
		self.batch_size = batch_size
		self.microbatch = microbatch if microbatch > 0 else batch_size
		self.lr = lr
		self.ema_rate = (
			[ema_rate]
			if isinstance(ema_rate, float)
			else [float(x) for x in ema_rate.split(",")]
		)
		self.log_interval = log_interval
		self.save_interval = save_interval
		self.resume_checkpoint = resume_checkpoint
		self.schedule_sampler = schedule_sampler
		self.weight_decay = weight_decay
		self.lr_anneal_steps = lr_anneal_steps
		self.max_training_steps = max_training_steps

		self.step = 0
		self.resume_step = 0
		self.global_batch = self.batch_size * get_world_size()

		self.model_params = list(self.model.parameters())
		self.master_params = self.model_params
		self.lg_loss_scale = INITIAL_LOG_LOSS_SCALE
		self.sync_cuda = is_cuda_available()

		self._load_and_sync_parameters()

		########Ajout
		start= time.time()
		self.q_over_f0=torch.randn(self.batch_size , 1, 34, 34)
		self.u_noise_f = torch.randn(self.batch_size, 1, 34, 33)      # shape [1, 34, 33]
		self.v_noise_f = torch.randn(self.batch_size, 1, 33, 34)
		 
		self.rand_adv = torch.jit.trace(arakawa_adv, (self.q_over_f0, self.u_noise_f, self.v_noise_f))
		self.var_laplacian_h = torch.jit.trace(laplacian_h_nobc, (self.q_over_f0 )) 

		end = time.time()
		print(f"Time for tracing rand_adv: {end - start:.2f} seconds")
		#####end

		# Nombre total de paramètres
		total_params = sum(p.numel() for p in model.parameters())

		# Nombre de paramètres entraînables
		trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

		print(f"Nombre total de paramètres : {total_params}")
		print(f"Nombre de paramètres entraînables : {trainable_params}")
		
		self.opt = AdamW(self.master_params, lr=self.lr, weight_decay=self.weight_decay)
		if self.resume_step:
			self._load_optimizer_state()
			# Model was resumed, either due to a restart or a checkpoint
			# being specified at the command line.
			self.ema_params = [
				self._load_ema_parameters(rate) for rate in self.ema_rate
			]
		else:
			self.ema_params = [
				deepcopy(self.master_params) for _ in range(len(self.ema_rate))
			]

		if is_cuda_available():
			self.use_ddp = True
			self.ddp_model = DDP(
				self.model,
				device_ids=[get_device()],
				output_device=get_device(),
				broadcast_buffers=False,
				bucket_cap_mb=128,
				find_unused_parameters=False,
			)
		else:
			if get_world_size() > 1:
				warn(
					"Distributed training requires CUDA. "
					"Gradients will not be synchronized properly!"
				)
			self.use_ddp = False
			self.ddp_model = self.model

	def _load_and_sync_parameters(self):
		resume_checkpoint = find_resume_checkpoint() or self.resume_checkpoint

		if resume_checkpoint:
			self.resume_step = parse_resume_step_from_filename(resume_checkpoint)
			print(f"Resuming from step {self.resume_step}")
			if get_rank() == 0:
				log(f"loading model from checkpoint: {resume_checkpoint}...")
				self.model.load_state_dict(
					load_state_dict(
						resume_checkpoint, map_location=get_device()
					)
				)

		sync_params(self.model.parameters())

	def _load_ema_parameters(self, rate):
		ema_params = deepcopy(self.master_params)

		main_checkpoint = find_resume_checkpoint() or self.resume_checkpoint
		ema_checkpoint = find_ema_checkpoint(main_checkpoint, self.resume_step, rate)
		if ema_checkpoint:
			if get_rank() == 0:
				log(f"loading EMA from checkpoint: {ema_checkpoint}...")
				state_dict = load_state_dict(
					ema_checkpoint, map_location=get_device()
				)
				ema_params = self._state_dict_to_master_params(state_dict)

		sync_params(ema_params)
		return ema_params

	def _load_optimizer_state(self):
		main_checkpoint = find_resume_checkpoint() or self.resume_checkpoint
		opt_checkpoint = join(
			dirname(main_checkpoint), f"opt_{self.resume_step:06}.pt"
		)
		if exists(opt_checkpoint):
			log(f"loading optimizer state from checkpoint: {opt_checkpoint}")
			state_dict = load_state_dict(
				opt_checkpoint, map_location=get_device()
			)
			self.opt.load_state_dict(state_dict)

	def run_loop(self):
		print("step",self.step)
		start = time.time()
		while (
			not self.lr_anneal_steps
			or self.step + self.resume_step < self.lr_anneal_steps
		) and (
			self.max_training_steps is None
			or self.step + self.resume_step < self.max_training_steps
		):
			batch, cond = next(self.data)
			self.run_step(batch, cond)
			# self.run_step(batch, cond)
			if self.step%1000==0:
				end = time.time()
				print(f"Time for  {self.step}/{self.max_training_steps} iter {end - start:.2f} seconds")
			if self.step % self.log_interval == 0:
				dumpkvs()
			if self.step % self.save_interval == 0:
				self.save()
				# Run for a finite amount of time in integration tests.
				if os.environ.get("DIFFUSION_TRAINING_TEST", "") and self.step > 0:
					return
			self.step += 1
		# Save the last checkpoint if it wasn't already saved.
		if (self.step - 1) % self.save_interval != 0:
			self.save()

	def run_step(self, batch, cond):
		self.forward_backward(batch, cond)
		self.optimize_normal()
		self.log_step()

	def forward_backward(self, batch, cond):
		zero_grad(self.model_params)
		for i in range(0, batch.shape[0], self.microbatch):
			micro = batch[i : i + self.microbatch].to(get_device())
			micro_cond = {
				k: v[i : i + self.microbatch].to(get_device())
				for k, v in cond.items()
			}
			last_batch = (i + self.microbatch) >= batch.shape[0]
			t, weights = self.schedule_sampler.sample(micro.shape[0], get_device())

			# compute_losses = partial(
			# 	self.diffusion.training_losses,
			# 	self.ddp_model,
			# 	micro,
			# 	t,
			# 	model_kwargs=micro_cond, 
			# )
			compute_losses = partial(
				self.diffusion.training_losses,
				self.ddp_model,
				micro,
				t,
				self.rand_adv,
				self.var_laplacian_h,
				model_kwargs=micro_cond,
			)

			if last_batch or not self.use_ddp:
				losses = compute_losses()
			else:
				with self.ddp_model.no_sync():
					losses = compute_losses()

			loss = (losses["loss"] * weights).mean()
			log_loss_dict(
				self.diffusion, t, {k: v * weights for k, v in losses.items()}
			)
			loss.backward()

	def optimize_normal(self):
		self._log_grad_norm()
		self._anneal_lr()
		self.opt.step()
		for rate, params in zip(self.ema_rate, self.ema_params):
			update_ema(params, self.master_params, rate=rate)

	def _log_grad_norm(self):
		sqsum = 0.0
		for p in self.master_params:
			sqsum += (p.grad ** 2).sum().item()
		logkv_mean("grad_norm", np_sqrt(sqsum))

	def _anneal_lr(self):
		if not self.lr_anneal_steps:
			return
		frac_done = (self.step + self.resume_step) / self.lr_anneal_steps
		lr = self.lr * (1 - frac_done)
		for param_group in self.opt.param_groups:
			param_group["lr"] = lr

	def log_step(self):
		logkv("step", self.step + self.resume_step)
		logkv("samples", (self.step + self.resume_step + 1) * self.global_batch)

	def save(self):
		def save_checkpoint(rate, params):
			state_dict = self._master_params_to_state_dict(params)
			if get_rank() == 0:
				log(f"saving model {rate}...")
				if not rate:
					filename = f"model_{(self.step+self.resume_step):06d}.pt"
				else:
					filename = f"ema_{rate}_{(self.step+self.resume_step):06d}.pt"
				with BlobFile(join(get_blob_logdir(), filename), "wb") as f:
					save(state_dict, f)

		save_checkpoint(0, self.master_params)
		for rate, params in zip(self.ema_rate, self.ema_params):
			save_checkpoint(rate, params)

		if get_rank() == 0:
			with BlobFile(
				join(get_blob_logdir(), f"opt_{(self.step+self.resume_step):06d}.pt"),
				"wb",
			) as f:
				save(self.opt.state_dict(), f)

		barrier()

	def _master_params_to_state_dict(self, master_params):
		state_dict = self.model.state_dict()
		for i, (name, _value) in enumerate(self.model.named_parameters()):
			assert name in state_dict
			state_dict[name] = master_params[i]
		return state_dict

	def _state_dict_to_master_params(self, state_dict):
		params = [state_dict[name] for name, _ in self.model.named_parameters()]
		return params