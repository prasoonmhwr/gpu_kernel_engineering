# 1. Timing helper -----------------------------------------------------------------
import torch
import numpy as np
import matplotlib.pyplot as plt
import torch._dynamo

def bench(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters / 1e3
 
 
N = 2**28                                   
x = torch.empty(N, dtype=torch.float32, device="cuda")
y = torch.empty_like(x)
t = bench(lambda: y.copy_(x))
BW_TBS = 2 * N * 4 / t / 1e12              
print(f"copy: {BW_TBS:.2f} TB/s")
 
 
PEAK_FP32 = 67      
PEAK_BF16 = 989     

def bound(intensity, peak):
    return min(peak, BW_TBS * intensity)    

mm_points = []
for n in [256, 512, 1024, 2048, 4096, 8192]:
    batch = max(1, 2**26 // n**2)           
    a = torch.randn(batch, n, n, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(batch, n, n, dtype=torch.bfloat16, device="cuda")
    t = bench(lambda: torch.bmm(a, b))
    tflops = 2 * batch * n**3 / t / 1e12
    mm_points.append((f"bf16 n={n}", n / 3, tflops))
    print(f"n={n:5d}  batch={batch:5d}  intensity={n/3:7.1f}  "
          f"bound={bound(n/3, PEAK_BF16):6.0f}  measured={tflops:6.0f} TFLOPS")
    del a, b
 
 
def make(repeat):
    def f(x):
        for _ in range(repeat):
            x = x * 1.0001 + 0.0001
        return x
    return f
 

 


# Optional: show the generated Triton kernel once (one load, a chain of FMAs, one store).
# Run this on a single repeat, then switch logging off before the timed sweep.
# import torch._logging
# torch._logging.set_logs(output_code=True)

# torch._dynamo.reset()
# f = torch.compile(make(8))
# f(x)

x = torch.randn(2**28, device="cuda")         
sweep_points = []
for repeat in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]:
    torch._dynamo.reset()
    f = torch.compile(make(repeat))
    t = bench(lambda: f(x))
    flops = 2 * repeat * x.numel()
    tflops = flops / t / 1e12
    sweep_points.append((f"repeat={repeat}", repeat / 4, tflops))
    print(f"repeat={repeat:4d}  intensity={repeat/4:6.2f}  "
          f"bound={bound(repeat/4, PEAK_FP32):6.2f}  "
          f"{t*1e3:7.3f} ms  {tflops:6.2f} TFLOPS")
 
 
for p in range(8,29,4):
  x = torch.randn(2**p, device="cuda")
  t= bench(lambda: x+1)
  print(f"2^{p:2d} elements {t*1e6:9.1f} us {2*4*x.numel() / t / 1e9:9.1f} GB/s")
 
 



def plot_roofline(roofs, bw_tbs, points, path=None):
    """roofs: [(label, peak_tflops)]; points: [(name, intensity, tflops)]"""
    plt.figure(figsize=(14, 8), dpi=120)
    I = np.logspace(-2, 4, 200)
    for label, peak in roofs:
        plt.loglog(I, np.minimum(peak, bw_tbs * I), lw=2, label=label)  
    for name, intensity, tflops in points:
        plt.plot(intensity, tflops, "o", color="black")
        plt.annotate(name, (intensity, tflops), fontsize=7)
    plt.xlabel("arithmetic intensity (FLOP/byte)")
    plt.ylabel("performance (TFLOPS)")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    if path:
        plt.savefig(path, dpi=200)
    plt.show()

ROOFS = [("FP32 CUDA cores", PEAK_FP32), ("BF16 tensor cores, dense", PEAK_BF16)]
 
plot_roofline(ROOFS, BW_TBS, mm_points + sweep_points)