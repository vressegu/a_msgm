from argparse          import ArgumentTypeError
from blobfile          import BlobFile
from io                import BytesIO
from mpi4py            import MPI
from os.path           import exists
from torch             import device, no_grad, load
from torch.cuda        import is_available as is_cuda_available
from torch.distributed import broadcast

from model.logger   import info


GPUS_PER_NODE = 4


def str2bool(v):
	if isinstance(v, bool):
		return v
	if v.lower() in ("yes", "true", "t", "y", "1"):
		return True
	elif v.lower() in ("no", "false", "f", "n", "0"):
		return False
	else:
		raise ArgumentTypeError("boolean value expected")


def get_device() :
	if is_cuda_available() :
		return device("cuda:1")
	return device("cpu")


def load_state_dict(path, **kwargs):
	"""
	Load a PyTorch file without redundant fetches across MPI ranks.
	"""
	# Handle missing files by grabbing most recent model instead.
	# File name format is whatever_step.pt
	prefix, step = path.rsplit('_', maxsplit=1)
	step = int(step[:-len(".pt")])
	get_name = lambda step: f"{prefix}_{step:06d}.pt"
	while step >= 0 and not exists(get_name(step)):
		step -= 10000
	if step < 0:
		raise ValueError(f"Did not find any model for {path}")
	info(f"Use model step {step} for {path}")

	with BlobFile(get_name(step), "rb") as f:
		data = f.read()
	#data = MPI.COMM_WORLD.bcast(data)
	return load(BytesIO(data), **kwargs)


def sync_params(params):
	for p in params:
		with no_grad():
			broadcast(p.detach(), 0)

def zero_grad(model_params):
    for param in model_params:
        # Taken from https://pytorch.org/docs/stable/_modules/torch/optim/optimizer.html#Optimizer.add_param_group
        if param.grad is not None:
            param.grad.detach_()
            param.grad.zero_()