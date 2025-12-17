import torch


class InnerLoopSolver:
    """
    Only solves w2 (drag) and w3 (ground).
    Returns w_star with shape [B,1,5], other entries are 0.
    """

    def __init__(self, device, ridge=1e-3):
        self.device = device
        self.ridge = float(ridge)

    @torch.no_grad()
    def solve_w_star(self, b2, b3, a_target, w2_max=20.0, w3_max=20.0):
        """
        b2, b3: [B,1,3] basis vectors for drag and ground
        a_target: [B,1,3]
        """
        B = a_target.shape[0]

        # Build small system with 2 bases: [B,2,3]
        Bmat = torch.stack([b2, b3], dim=-2).squeeze(1)    # [B,2,3]
        y = a_target.squeeze(1)                             # [B,3]

        BtB = torch.einsum("bij,bkj->bik", Bmat, Bmat)      # [B,2,2]
        BtB = BtB + self.ridge * torch.eye(2, device=Bmat.device, dtype=Bmat.dtype).unsqueeze(0)
        Bty = torch.einsum("bij,bj->bi", Bmat, y)           # [B,2]
        w = torch.linalg.solve(BtB, Bty)                    # [B,2]

        # constraints w2,w3 >= 0 + clamp
        w[:, 0].clamp_(0.0, float(w2_max))
        w[:, 1].clamp_(0.0, float(w3_max))

        w_star = torch.zeros((B, 1, 5), device=Bmat.device, dtype=Bmat.dtype)
        w_star[:, 0, 2] = w[:, 0]  # w2
        w_star[:, 0, 3] = w[:, 1]  # w3
        return w_star


