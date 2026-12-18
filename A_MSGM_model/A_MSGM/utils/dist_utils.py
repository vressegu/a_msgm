import os

from socket            import AF_INET, gethostbyname, getfqdn, socket, SOL_SOCKET, SO_REUSEADDR, SOCK_STREAM
from torch             import device
from torch.cuda        import is_available as is_cuda_available
from torch.distributed import init_process_group, is_initialized
from mpi4py            import MPI

GPUS_PER_NODE = 1

SETUP_RETRY_COUNT = 3


# Set of functions to parallelize processing


def _find_free_port():
	try:
		s = socket(AF_INET, SOCK_STREAM)
		s.bind(("", 0))
		s.setsockopt(SOL_SOCKET, SO_REUSEADDR, 1)
		return s.getsockname()[1]
	finally:
		s.close()


def get_device() :
	if is_cuda_available() :
		return device("cuda:1")
	return device("cpu")


def setup_dist():
	"""
	Setup a distributed process group.
	"""
	if is_initialized():
		return

	comm = MPI.COMM_WORLD
	backend = "gloo"

	if backend == "gloo":
		hostname = "localhost"
	else:
		hostname = gethostbyname(getfqdn())
	os.environ["MASTER_ADDR"] = comm.bcast(hostname, root=0)
	os.environ["RANK"] = str(comm.rank)
	os.environ["WORLD_SIZE"] = str(comm.size)

	port = comm.bcast(_find_free_port(), root=0)
	os.environ["MASTER_PORT"] = str(port)
	init_process_group(backend=backend, init_method="env://")