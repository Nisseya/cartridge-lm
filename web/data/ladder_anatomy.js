window.LADDER_ANATOMY = [
  {
    "key": "S1_baseline",
    "run_name": "ladder_S_1_baseline_8L",
    "arch": "baseline_gpt",
    "total": 49358336,
    "embeddings": 25755648,
    "mixer_total": 6296576,
    "ffn_total": 17305600,
    "cold_mem_total": 0,
    "aux_total": 512,
    "active_non_emb": 23602688,
    "flops_per_tok": 166781952.0,
    "layers": [
      {
        "name": "Layer 0",
        "kind": "GQA Attention",
        "mixer": 787072,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "Layer 1",
        "kind": "GQA Attention",
        "mixer": 787072,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "Layer 2",
        "kind": "GQA Attention",
        "mixer": 787072,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "Layer 3",
        "kind": "GQA Attention",
        "mixer": 787072,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "Layer 4",
        "kind": "GQA Attention",
        "mixer": 787072,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "Layer 5",
        "kind": "GQA Attention",
        "mixer": 787072,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "Layer 6",
        "kind": "GQA Attention",
        "mixer": 787072,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "Layer 7",
        "kind": "GQA Attention",
        "mixer": 787072,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      }
    ]
  },
  {
    "key": "S2_engram",
    "run_name": "ladder_S_2_qwen4_engram",
    "arch": "micro_qwen4_engram",
    "total": 68032736,
    "embeddings": 25755648,
    "mixer_total": 7930592,
    "ffn_total": 17305600,
    "cold_mem_total": 16777216,
    "aux_total": 263680,
    "active_non_emb": 25499872,
    "flops_per_tok": 162820416.0,
    "layers": [
      {
        "name": "Layer 0",
        "kind": "Triton DeltaNet O(1)",
        "mixer": 1059408,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "Layer 1 + Engram N-gram (65k)",
        "kind": "Triton DeltaNet O(1)",
        "mixer": 1059408,
        "ffn": 2163200,
        "cold_mem": 16777216,
        "aux": 263168,
        "active_frac": 1.0
      },
      {
        "name": "Layer 2",
        "kind": "Triton DeltaNet O(1)",
        "mixer": 1059408,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "Layer 3",
        "kind": "GQA Attention",
        "mixer": 787072,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "Layer 4",
        "kind": "Triton DeltaNet O(1)",
        "mixer": 1059408,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "Layer 5",
        "kind": "Triton DeltaNet O(1)",
        "mixer": 1059408,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "Layer 6",
        "kind": "Triton DeltaNet O(1)",
        "mixer": 1059408,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "Layer 7",
        "kind": "GQA Attention",
        "mixer": 787072,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      }
    ]
  },
  {
    "key": "S3_pkm",
    "run_name": "ladder_S_3_qwen4_pkm",
    "arch": "micro_qwen4_pkm",
    "total": 68426080,
    "embeddings": 25755648,
    "mixer_total": 7930592,
    "ffn_total": 17305600,
    "cold_mem_total": 16777216,
    "aux_total": 657024,
    "active_non_emb": 25893216,
    "flops_per_tok": 165278016.0,
    "layers": [
      {
        "name": "Layer 0",
        "kind": "Triton DeltaNet O(1)",
        "mixer": 1059408,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "Layer 1 + PKM Sémantique (65k)",
        "kind": "Triton DeltaNet O(1)",
        "mixer": 1059408,
        "ffn": 2163200,
        "cold_mem": 16777216,
        "aux": 656512,
        "active_frac": 1.0
      },
      {
        "name": "Layer 2",
        "kind": "Triton DeltaNet O(1)",
        "mixer": 1059408,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "Layer 3",
        "kind": "GQA Attention",
        "mixer": 787072,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "Layer 4",
        "kind": "Triton DeltaNet O(1)",
        "mixer": 1059408,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "Layer 5",
        "kind": "Triton DeltaNet O(1)",
        "mixer": 1059408,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "Layer 6",
        "kind": "Triton DeltaNet O(1)",
        "mixer": 1059408,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "Layer 7",
        "kind": "GQA Attention",
        "mixer": 787072,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      }
    ]
  },
  {
    "key": "S4_looped_pkm",
    "run_name": "ladder_S_4_qwen4_looped_pkm",
    "arch": "micro_qwen4_looped_pkm",
    "total": 58788469,
    "embeddings": 25755648,
    "mixer_total": 4752368,
    "ffn_total": 10816000,
    "cold_mem_total": 16777216,
    "aux_total": 687237,
    "active_non_emb": 16255605,
    "flops_per_tok": 152671920.0,
    "layers": [
      {
        "name": "Prelude (L0)",
        "kind": "Triton DeltaNet O(1)",
        "mixer": 1059408,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "Core 0 (bouclé 3×)",
        "kind": "Core·DeltaNet (×3 MoD)",
        "mixer": 1059408,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 30213,
        "active_frac": 1.0
      },
      {
        "name": "Core 1 (bouclé 3×)",
        "kind": "Core·DeltaNet (×3 MoD)",
        "mixer": 1059408,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "Core 2 (bouclé 3×)",
        "kind": "Core·GQA (×3 MoD)",
        "mixer": 787072,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      },
      {
        "name": "PKM Sémantique (multi-sauts 3×)",
        "kind": "Mémoire Froide 65k",
        "mixer": 0,
        "ffn": 0,
        "cold_mem": 16777216,
        "aux": 656512,
        "active_frac": 0.00024
      },
      {
        "name": "Coda (Sortie)",
        "kind": "GQA Attention",
        "mixer": 787072,
        "ffn": 2163200,
        "cold_mem": 0,
        "aux": 0,
        "active_frac": 1.0
      }
    ]
  }
];
