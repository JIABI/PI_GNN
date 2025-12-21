import torch

import torch.nn as nn

import torch.nn.functional as F

from .kan import KANMLP

from .physics_kan_boids import PhysicsKANBoidsEdge


def knn_graph(pos, k=8):
    """

    pos: [B,N,2]

    returns edge_index: [2, E] where E=B*N*k, edges i->j

    """

    B, N, _ = pos.shape

    d = torch.cdist(pos, pos)  # [B,N,N]

    eye = torch.eye(N, device=pos.device).bool()[None]

    d = d.masked_fill(eye, 1e9)

    nn_idx = torch.topk(d, k=k, dim=-1, largest=False).indices  # [B,N,k]

    src = torch.arange(N, device=pos.device)[None, :, None].expand(B, N, k)

    dst = nn_idx

    b_off = (torch.arange(B, device=pos.device) * N)[:, None, None]

    src = (src + b_off).reshape(-1)

    dst = (dst + b_off).reshape(-1)

    return torch.stack([src, dst], dim=0)  # [2,E]


class MLP(nn.Module):

    def __init__(self, in_dim, hidden, out_dim, depth=2):
        super().__init__()

        layers = []

        d = in_dim

        for _ in range(depth - 1):
            layers += [nn.Linear(d, hidden), nn.ReLU(inplace=True)]

            d = hidden

        layers += [nn.Linear(d, out_dim)]

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MessagePassingGNN(nn.Module):
    """

    Node feature update GNN with three message mixers:

      - mlp: edge MLP

      - kan: edge KAN MLP

      - physick: PhysicsKANBoidsEdge (explicit boids bases + kernel bank)

    """

    def __init__(

            self,

            node_dim: int,

            action_vocab: int,

            hidden: int = 128,

            msg_dim: int = 128,

            layers: int = 3,

            mixer: str = "physick",

            k: int = 8,

            kernel_banks: int = 16,

    ):

        super().__init__()

        self.k = k

        self.layers = layers

        self.mixer = mixer.lower()

        self.action_emb = nn.Embedding(action_vocab, 16)

        # node update networks

        self.node_up = nn.ModuleList([

            MLP(node_dim + msg_dim, hidden, node_dim, depth=2) for _ in range(layers)

        ])

        # message networks

        # edge features for mlp/kan:

        # xi,xj,dp(2),dv(2),dist(1),action_emb(16) => 2*node + 2+2+1+16

        edge_in = node_dim * 2 + 2 + 2 + 1 + 16

        if self.mixer == "mlp":

            self.msg = nn.ModuleList([MLP(edge_in, hidden, msg_dim, depth=3) for _ in range(layers)])

        elif self.mixer == "kan":

            # assumes you replaced kan.py with vectorized implementation; keep depth small for speed

            self.msg = nn.ModuleList([KANMLP(edge_in, hidden, msg_dim, depth=2, grid_size=16, out_chunk=32)

                                      for _ in range(layers)])

        elif self.mixer == "physick":

            # use dedicated physics kernel per layer (you can share if you want)

            self.phys = nn.ModuleList([

                PhysicsKANBoidsEdge(

                    action_emb_dim=16,

                    K=kernel_banks,

                    msg_dim=msg_dim,

                    hidden=hidden,

                    r_max=0.6,

                    use_residual=True,

                ) for _ in range(layers)

            ])

        else:

            raise ValueError(f"Unknown mixer: {mixer}")

    def forward(self, x_node, pos, vel, action):

        """

        x_node: [B,N,D]

        pos: [B,N,2] in [0,1)

        vel: [B,N,2]

        action: [B,N] int64

        """

        B, N, D = x_node.shape

        edge_index = knn_graph(pos, k=self.k)  # [2,E]

        # flatten

        x = x_node.reshape(B * N, D)

        p = pos.reshape(B * N, 2)

        v = vel.reshape(B * N, 2)

        a = action.reshape(B * N)

        aemb = self.action_emb(a)  # [BN,16]

        src = edge_index[0].long()

        dst = edge_index[1].long()

        for l in range(self.layers):

            if self.mixer in ("mlp", "kan"):

                xi = x[src]

                xj = x[dst]

                dp = p[dst] - p[src]

                # note: for mlp/kan we leave dp raw; if you want, you can also wrap it

                dv = v[dst] - v[src]

                dist = torch.norm(dp, dim=-1, keepdim=True) + 1e-6

                feat = torch.cat([xi, xj, dp, dv, dist, aemb[src]], dim=-1)

                m = self.msg[l](feat)  # [E,msg_dim]

            else:

                # physick uses periodic dp internally + explicit bases

                m = self.phys[l](

                    p_i=p[src], v_i=v[src],

                    p_j=p[dst], v_j=v[dst],

                    action_emb_i=aemb[src],

                )  # [E,msg_dim]

            # aggregate to src nodes (sum)

            # AMP-safe aggregation: accumulate in FP32, cast back

            msg = torch.zeros((B * N, m.shape[-1]), device=x.device, dtype=torch.float32)

            msg.index_add_(0, src, m.float())

            msg = msg.to(dtype=x.dtype)

            x = x + self.node_up[l](torch.cat([x, msg], dim=-1))

        return x.reshape(B, N, D)



