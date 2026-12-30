"""Token-to-same-token Jacobian, other input tokens held fixed."""
import torch


def spectral(f, x, seed, steps):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(x.shape, generator=g)
    v /= v.norm()
    _, pull = torch.func.vjp(f, x)
    trace = []
    for _ in range(steps):
        _, y = torch.func.jvp(f, (x,), (v,))
        s = y.norm()
        z = pull(y)[0]
        residual = (z - s.square()*v).norm()/z.norm()
        trace.append([float(s), float(residual)])
        v = z/z.norm()
    # Independent central difference check along the last updated direction.
    step = x.norm()*0.003
    fd = (f(x+step*v)-f(x-step*v))/(2*step)
    _, tangent = torch.func.jvp(f, (x,), (v,))
    return trace, float((fd-tangent).norm()/tangent.norm()), v, tangent

