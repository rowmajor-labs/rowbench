/* Verified baseline telemetry from results/baseline.json (RowBench v0.1) */
window.ROWBENCH_DATA = {
  meta: {
    version: "0.1",
    date: "2026-12-22",
    timestamp: "2026-12-22T20:19:10.511165+00:00",
    gpu: "NVIDIA GeForce RTX 5060 Ti",
    architecture: "Blackwell (sm_120)",
    capability: "12.0",
    vram_gb: 15.93,
    vram_label: "16 GB",
    multi_processor_count: 36,
    sm_clock_ghz: 2.572,
    device_bandwidth_gbs: 403.2,
    python: "3.12.10",
    torch: "2.14.1+cu130",
    cuda_runtime: "13.0",
    cuda_toolkit: "13.5",
    triton: "3.9.0",
    platform: "Windows 11",
    calibration_geomean: 1.0034,
    calibration_range: "0.9862–1.0267",
    tasks_passed: 6,
    tasks_total: 6,
    shapes_total: 28
  },
  order: [
    "decode_attention",
    "int8_gemv",
    "rope",
    "softmax",
    "rmsnorm",
    "swiglu"
  ],
  tasks: {
    decode_attention: {
      name: "decode_attention",
      category: "Attention",
      description: "GQA single-token decode attention (Q: B,Hq,1,D; K/V: B,Hkv,S,D).",
      baseline_label: "SDPA + GQA (CUDA)",
      headroom: "6–12×",
      high_headroom: true,
      speedup_geomean: 1.0008,
      bw_range: "33.8–67.4 GB/s",
      pct_min: 8.4,
      pct_max: 16.7,
      pct_range: "8.4–16.7%",
      worst_shape: "B=1 Hq=64 Hkv=8 S=32768 D=128",
      note: "Memory-bound long-KV decode drops to 8.4% of measured copy bandwidth at S=32768 even with PyTorch SDPA.",
      rows: [
        { shape: "B=8 Hq=32 Hkv=8 S=2048 D=128", correct: true, max_abs_err: 7.323920726776123e-05, baseline_ms: 1.00896, candidate_ms: 1.00691, speedup: 1.002, bandwidth_gbs: 66.8, pct_of_copy_bw: 16.6, tflops: 0.267 },
        { shape: "B=4 Hq=32 Hkv=8 S=8192 D=128", correct: true, max_abs_err: 3.865361213684082e-05, baseline_ms: 1.99674, candidate_ms: 1.99501, speedup: 1.0009, bandwidth_gbs: 67.3, pct_of_copy_bw: 16.7, tflops: 0.269 },
        { shape: "B=2 Hq=32 Hkv=8 S=16384 D=128", correct: true, max_abs_err: 1.9900500774383545e-05, baseline_ms: 1.99149, candidate_ms: 1.99309, speedup: 0.9992, bandwidth_gbs: 67.4, pct_of_copy_bw: 16.7, tflops: 0.269 },
        { shape: "B=1 Hq=64 Hkv=8 S=32768 D=128", correct: true, max_abs_err: 1.706928014755249e-05, baseline_ms: 3.97926, candidate_ms: 3.97411, speedup: 1.0013, bandwidth_gbs: 33.8, pct_of_copy_bw: 8.4, tflops: 0.27 }
      ]
    },
    int8_gemv: {
      name: "int8_gemv",
      category: "Quantized",
      description: "W8A16 linear: fp16 activations × int8 weights with per-row scales (decode shapes).",
      baseline_label: "torch.compile dequant + cuBLAS",
      headroom: "5×",
      high_headroom: true,
      speedup_geomean: 0.9945,
      bw_range: "74.6–77.9 GB/s",
      pct_min: 18.5,
      pct_max: 19.3,
      pct_range: "18.5–19.3%",
      worst_shape: "M=8 N=28672 K=4096",
      note: "Unfused dequantization and cuBLAS launch overhead keep W8A16 decode below 20% of copy bandwidth across all 6 shapes.",
      rows: [
        { shape: "M=1 N=8192 K=4096", correct: true, max_abs_err: 0.0318603515625, baseline_ms: 0.41574, candidate_ms: 0.43261, speedup: 0.961, bandwidth_gbs: 77.7, pct_of_copy_bw: 19.3, tflops: 0.155 },
        { shape: "M=4 N=8192 K=4096", correct: true, max_abs_err: 0.0304412841796875, baseline_ms: 0.444, candidate_ms: 0.43219, speedup: 1.0273, bandwidth_gbs: 77.9, pct_of_copy_bw: 19.3, tflops: 0.621 },
        { shape: "M=32 N=8192 K=4096", correct: true, max_abs_err: 0.03141021728515625, baseline_ms: 0.43862, candidate_ms: 0.44173, speedup: 0.993, bandwidth_gbs: 77.8, pct_of_copy_bw: 19.3, tflops: 4.862 },
        { shape: "M=128 N=8192 K=4096", correct: true, max_abs_err: 0.070556640625, baseline_ms: 0.48579, candidate_ms: 0.49155, speedup: 0.9883, bandwidth_gbs: 74.7, pct_of_copy_bw: 18.5, tflops: 17.475 },
        { shape: "M=8 N=28672 K=4096", correct: true, max_abs_err: 0.03145599365234375, baseline_ms: 1.57955, candidate_ms: 1.58208, speedup: 0.9984, bandwidth_gbs: 74.6, pct_of_copy_bw: 18.5, tflops: 1.188 },
        { shape: "M=8 N=4096 K=14336", correct: true, max_abs_err: 0.05792236328125, baseline_ms: 0.77414, candidate_ms: 0.77414, speedup: 1.0, bandwidth_gbs: 76.2, pct_of_copy_bw: 18.9, tflops: 1.214 }
      ]
    },
    rope: {
      name: "rope",
      category: "Memory-bound",
      description: "Rotary position embedding, half-split convention, fp32 cos/sin cache.",
      baseline_label: "torch.compile dynamic (fused)",
      headroom: "Modest",
      high_headroom: false,
      speedup_geomean: 1.0066,
      bw_range: "333.0–349.9 GB/s",
      pct_min: 82.6,
      pct_max: 86.8,
      pct_range: "82.6–86.8%",
      worst_shape: "B=8 H=16 S=4096 D=64",
      note: "Dynamic torch.compile fusion brings RoPE close to copy roofline with ~13–17% remaining bandwidth headroom.",
      rows: [
        { shape: "B=4 H=32 S=4096 D=128", correct: true, max_abs_err: 0.001953125, baseline_ms: 0.80662, candidate_ms: 0.80867, speedup: 0.9975, bandwidth_gbs: 337.1, pct_of_copy_bw: 83.6, tflops: null },
        { shape: "B=8 H=32 S=2048 D=128", correct: true, max_abs_err: 0.001953125, baseline_ms: 0.79638, candidate_ms: 0.80048, speedup: 0.9949, bandwidth_gbs: 338.0, pct_of_copy_bw: 83.8, tflops: null },
        { shape: "B=1 H=32 S=8192 D=128", correct: true, max_abs_err: 0.0019526481628417969, baseline_ms: 0.42157, candidate_ms: 0.40758, speedup: 1.0343, bandwidth_gbs: 349.9, pct_of_copy_bw: 86.8, tflops: null },
        { shape: "B=8 H=16 S=4096 D=64", correct: true, max_abs_err: 0.0019497871398925781, baseline_ms: 0.40934, candidate_ms: 0.40931, speedup: 1.0001, bandwidth_gbs: 333.0, pct_of_copy_bw: 82.6, tflops: null }
      ]
    },
    softmax: {
      name: "softmax",
      category: "Reduction",
      description: "Row-wise softmax over large vocab / logit matrices.",
      baseline_label: "PyTorch CUDA softmax",
      headroom: "Modest",
      high_headroom: false,
      speedup_geomean: 0.9862,
      bw_range: "328.7–376.2 GB/s",
      pct_min: 81.5,
      pct_max: 93.3,
      pct_range: "81.5–93.3%",
      worst_shape: "R=8192 C=8192",
      note: "PyTorch's CUDA softmax reaches 81.5–93.3% of copy bandwidth across square and wide-vocabulary logit matrices.",
      rows: [
        { shape: "R=4096 C=32000", correct: true, max_abs_err: 5.62518835067749e-05, baseline_ms: 1.48349, candidate_ms: 1.48787, speedup: 0.9971, bandwidth_gbs: 352.4, pct_of_copy_bw: 87.4, tflops: null },
        { shape: "R=8192 C=8192", correct: true, max_abs_err: 0.00012952089309692383, baseline_ms: 0.80896, candidate_ms: 0.81661, speedup: 0.9906, bandwidth_gbs: 328.7, pct_of_copy_bw: 81.5, tflops: null },
        { shape: "R=32768 C=2048", correct: true, max_abs_err: 0.00024175643920898438, baseline_ms: 0.72701, candidate_ms: 0.74957, speedup: 0.9699, bandwidth_gbs: 358.1, pct_of_copy_bw: 88.8, tflops: null },
        { shape: "R=512 C=152064", correct: true, max_abs_err: 1.099705696105957e-05, baseline_ms: 0.81734, candidate_ms: 0.82784, speedup: 0.9873, bandwidth_gbs: 376.2, pct_of_copy_bw: 93.3, tflops: null }
      ]
    },
    rmsnorm: {
      name: "rmsnorm",
      category: "Memory-bound",
      description: "RMSNorm over the last dim (fp16 in/out, fp32 weights math).",
      baseline_label: "PyTorch fused rms_norm (CUDA)",
      headroom: "Saturated",
      high_headroom: false,
      speedup_geomean: 1.0267,
      bw_range: "381.1–522.8 GB/s",
      pct_min: 94.5,
      pct_max: 129.7,
      pct_range: "94.5–129.7%",
      worst_shape: "M=32768 N=1024",
      note: "Fused rms_norm saturates copy bandwidth (with L2 residency pushing M=2048 N=7168 to 129.7%). Starter Triton check: 1.002× geomean.",
      rows: [
        { shape: "M=8192 N=4096", correct: true, max_abs_err: 0.0021924972534179688, baseline_ms: 0.32256, candidate_ms: 0.34406, speedup: 0.9375, bandwidth_gbs: 390.1, pct_of_copy_bw: 96.8, tflops: null },
        { shape: "M=16384 N=2048", correct: true, max_abs_err: 0.001953125, baseline_ms: 0.33946, candidate_ms: 0.30557, speedup: 1.1109, bandwidth_gbs: 439.3, pct_of_copy_bw: 109.0, tflops: null },
        { shape: "M=4096 N=8192", correct: true, max_abs_err: 0.001953601837158203, baseline_ms: 0.34867, candidate_ms: 0.34176, speedup: 1.0202, bandwidth_gbs: 392.8, pct_of_copy_bw: 97.4, tflops: null },
        { shape: "M=2048 N=7168", correct: true, max_abs_err: 0.001953125, baseline_ms: 0.12256, candidate_ms: 0.11235, speedup: 1.0909, bandwidth_gbs: 522.8, pct_of_copy_bw: 129.7, tflops: null },
        { shape: "M=32768 N=1024", correct: true, max_abs_err: 0.001953125, baseline_ms: 0.34659, candidate_ms: 0.35216, speedup: 0.9842, bandwidth_gbs: 381.1, pct_of_copy_bw: 94.5, tflops: null }
      ]
    },
    swiglu: {
      name: "swiglu",
      category: "Memory-bound",
      description: "Fused SiLU(gate) × up elementwise MLP activation.",
      baseline_label: "torch.compile dynamic (fused)",
      headroom: "Saturated",
      high_headroom: false,
      speedup_geomean: 1.0061,
      bw_range: "392.4–399.6 GB/s",
      pct_min: 97.3,
      pct_max: 99.1,
      pct_range: "97.3–99.1%",
      worst_shape: "M=16384 N=4096",
      note: "Already at 97.3–99.1% of measured copy bandwidth. Starter Triton check passes all 5 shapes at 1.024× (395–404 GB/s).",
      rows: [
        { shape: "M=8192 N=8192", correct: true, max_abs_err: 0.0101165771484375, baseline_ms: 1.01786, candidate_ms: 1.02576, speedup: 0.9923, bandwidth_gbs: 392.5, pct_of_copy_bw: 97.4, tflops: null },
        { shape: "M=4096 N=16384", correct: true, max_abs_err: 0.0101165771484375, baseline_ms: 1.02755, candidate_ms: 1.01376, speedup: 1.0136, bandwidth_gbs: 397.2, pct_of_copy_bw: 98.5, tflops: null },
        { shape: "M=16384 N=4096", correct: true, max_abs_err: 0.0101165771484375, baseline_ms: 1.02778, candidate_ms: 1.02605, speedup: 1.0017, bandwidth_gbs: 392.4, pct_of_copy_bw: 97.3, tflops: null },
        { shape: "M=2048 N=28672", correct: true, max_abs_err: 0.0101165771484375, baseline_ms: 0.89293, candidate_ms: 0.88842, speedup: 1.0051, bandwidth_gbs: 396.6, pct_of_copy_bw: 98.4, tflops: null },
        { shape: "M=32768 N=2048", correct: true, max_abs_err: 0.0101165771484375, baseline_ms: 1.02573, candidate_ms: 1.00762, speedup: 1.018, bandwidth_gbs: 399.6, pct_of_copy_bw: 99.1, tflops: null }
      ]
    }
  }
};
