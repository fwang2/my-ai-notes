# NVIDIA FP64 Notes: Blackwell, Rubin, VFMA, FMA, MMA, and DMMA

_Date: 2026-05-25_

## 1. Original question

The starting question was whether NVIDIA Blackwell and Rubin are "flattening" FP64 performance, and whether they still have hardware FP64 capability.

The working answer is:

- **Yes, NVIDIA still has native hardware FP64 capability.**
- But NVIDIA appears to be **de-emphasizing the scaling of native FP64 throughput** relative to low-precision AI throughput.
- For Rubin in particular, the public/performance framing separates:
  - **Native FP64 VFMA** performance, reported around the ~33 TFLOP/s class.
  - **Emulated FP64 DGEMM** performance, reported around the ~200 TFLOP/s class.

That distinction matters because the second number is not the same as a large native FP64 Tensor Core DMMA datapath.

## 2. Terminology

### FMA

**FMA** means **fused multiply-add**.

It computes:

```text
d = a * b + c
```

The multiply and add are fused into one operation, usually with one final rounding step. In FP64, this is a double-precision fused multiply-add.

### DFMA

**DFMA** means **double-precision fused multiply-add**.

It is essentially an FP64 FMA instruction or operation:

```text
d = a * b + c
```

where `a`, `b`, `c`, and `d` are double-precision values.

### VFMA

**VFMA** means **vector fused multiply-add**.

It is a vectorized or lane-parallel form of FMA. Conceptually:

```text
d0 = a0*b0 + c0
d1 = a1*b1 + c1
d2 = a2*b2 + c2
...
```

In this discussion, **FP64 VFMA** refers to the ordinary/general FP64 arithmetic pipeline, not the Tensor Core matrix-multiply pipeline.

### MMA

**MMA** means **matrix multiply-accumulate**.

It computes a small matrix-tile operation:

```text
D = A * B + C
```

On NVIDIA GPUs, MMA usually refers to the low-level instruction family used by Tensor Cores.

### DMMA

**DMMA** means **double-precision matrix multiply-accumulate**.

It is the FP64 version of MMA, historically associated with native FP64 Tensor Core matrix operations on architectures such as A100/H100.

A conceptual DMMA operation is:

```text
D_tile = A_tile * B_tile + C_tile
```

where the input and accumulation path are FP64.

### DGEMM

**DGEMM** is the BLAS/library-level double-precision general matrix multiply:

```text
C = alpha * A * B + beta * C
```

DGEMM is a high-level operation. It may be implemented using:
- ordinary FP64 FMA/VFMA instructions,
- native FP64 Tensor Core MMA/DMMA instructions,
- or emulated FP64 techniques built on lower-precision Tensor Cores.

## 3. Key distinction

The central distinction is:

```text
Native FP64 VFMA / DFMA:
    General-purpose hardware FP64 arithmetic.
    Useful for arbitrary FP64 CUDA kernels, not only dense GEMM.

Native FP64 DMMA:
    Tensor Core matrix-tile FP64 hardware path.
    Useful primarily for dense matrix operations.

Emulated FP64 DGEMM:
    Library-level FP64 matrix multiply implemented using lower-precision Tensor Cores
    plus decomposition, compensation, refinement, or similar numerical techniques.
```

These are not equivalent.

## 4. What the Rubin evidence suggests

A useful public framing for Rubin separates:

```text
FP64 VFMA:        ~33 TFLOP/s class
Emulated DGEMM:  ~200 TFLOP/s class
```

That split is the important clue.

If Rubin had a large native FP64 Tensor Core DMMA path comparable to earlier HPC-oriented NVIDIA Tensor Core FP64 paths, one would expect a published/native FP64 matrix throughput number. Instead, the high FP64 matrix number is described as **emulated DGEMM**, while the native FP64 number is listed as **VFMA**.

Therefore, the cautious inference is:

> Rubin appears to retain native hardware FP64 arithmetic through the VFMA/DFMA-class datapath, but the large advertised FP64 matrix performance is likely from Tensor-Core-assisted emulation rather than a proportionally scaled native FP64 DMMA datapath.

## 5. Why "VFMA" is a strong clue

The user's key observation was:

> VFMA is not the same as DFMA/DMMA. Isn't that enough indication that they do not support DMMA anymore?

The answer is:

- **VFMA is not DMMA.**
- VFMA describes a vector/scalar-style FP64 arithmetic path.
- DMMA describes a Tensor Core matrix-tile FP64 path.
- If public tables only list **FP64 VFMA** for native FP64 and separately list **emulated DGEMM** for higher matrix throughput, that is a strong sign that native FP64 Tensor Core DMMA is either:
  - absent,
  - not exposed,
  - not meaningfully scaled,
  - or not being advertised as the main FP64 matrix path.

The safest procurement/compiler/performance assumption is therefore:

> Do not assume Rubin provides an H100/A100-style native FP64 DMMA path unless NVIDIA publishes ISA/PTX/SASS documentation, a programming guide table, or a performance table explicitly listing native FP64 Tensor Core MMA/DMMA throughput.

## 6. Practical HPC implication

For scientific workloads, the distinction affects performance expectations.

### Dense linear algebra

Examples:
- DGEMM
- dense factorizations
- dense eigensolvers
- some block-sparse or batched dense kernels

These may benefit from NVIDIA's emulated FP64 matrix path if cuBLAS/cuSOLVER or related libraries can use it safely and effectively.

### General FP64 CUDA kernels

Examples:
- stencils
- particle methods
- reductions
- sparse solvers
- graph/irregular kernels
- custom PDE kernels
- memory-bound kernels
- ill-conditioned numerical kernels

These will usually be governed by:
- native FP64 VFMA/DFMA throughput,
- memory bandwidth,
- cache behavior,
- instruction mix,
- communication overhead,
- and numerical stability requirements.

They should not be expected to automatically achieve the advertised emulated-DGEMM FP64 rate.

## 7. Working conclusion

The clean summary is:

```text
Blackwell/Rubin still have native hardware FP64 capability.

However, for Rubin, public information suggests the native FP64 path is best understood
as VFMA/DFMA-class arithmetic, while the much larger FP64 matrix number is described
as emulated DGEMM using Tensor Cores.

Therefore, Rubin should not be assumed to have a large native FP64 DMMA Tensor Core
path in the same sense as A100/H100 unless NVIDIA explicitly documents it.
```

## 8. Current confidence level

| Claim | Confidence | Rationale |
|---|---:|---|
| Rubin has native hardware FP64 arithmetic | High | Public summaries report native FP64 VFMA around the 33 TFLOP/s class. |
| Rubin's large FP64 GEMM number is emulated | High | NVIDIA's cuBLAS material describes FP64 matrix speedups through floating-point emulation on Tensor Cores. |
| Rubin has a large native FP64 DMMA path comparable to A100/H100 | Low / unproven | Public framing emphasizes VFMA plus emulated DGEMM, not native FP64 Tensor Core DMMA throughput. |
| Users should benchmark real workloads before relying on emulated FP64 | High | Emulated DGEMM is workload- and library-path-dependent and may not apply to arbitrary kernels. |

## 9. Sources consulted

- NVIDIA Developer Blog, "Unlocking Tensor Core Performance with Floating Point Emulation in cuBLAS"  
  https://developer.nvidia.com/blog/unlocking-tensor-core-performance-with-floating-point-emulation-in-cublas/

- NVIDIA Tensor Cores product/architecture page  
  https://www.nvidia.com/en-us/data-center/tensor-cores/

- Glenn Lockwood, NVIDIA Rubin summary  
  https://glennklockwood.com/garden/processors/R200

- The Register, "How Nvidia is using emulation to turn AI FLOPS into FP64"  
  https://www.theregister.com/on-prem/2026/01/18/how-nvidia-is-using-emulation-to-turn-ai-flops-into-fp64/4802883

## 10. Suggested one-line takeaway

> Rubin appears to preserve native FP64 for general arithmetic, but the big FP64 matrix-performance story is emulated DGEMM on Tensor Cores, not clearly a native FP64 DMMA Tensor Core expansion.
