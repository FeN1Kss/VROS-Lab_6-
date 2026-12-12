import os

os.environ.setdefault("USE_LIBUV", "0")

import torch.distributed as dist

_Original = dist.TCPStore


class TCPStore(_Original):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("use_libuv", False)
        super().__init__(*args, **kwargs)


def apply():
    dist.TCPStore = TCPStore
    import sys
    import torch.distributed.rendezvous
    sys.modules["torch.distributed.rendezvous"].TCPStore = TCPStore
    try:
        import torch.distributed.elastic.rendezvous.c10d_rendezvous_backend as c10d_backend
        import torch.distributed.elastic.rendezvous.static_tcp_rendezvous as static_rdzv
        c10d_backend.TCPStore = TCPStore
        static_rdzv.TCPStore = TCPStore
    except ImportError:
        pass


apply()
