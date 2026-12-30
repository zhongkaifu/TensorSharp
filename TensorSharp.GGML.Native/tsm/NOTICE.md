# TensorSharp Metal kernels (tsm): third-party code

`kernels/quant.metal`, `kernels/units.metal` and `kernels/moe.metal` are copied unchanged from
[Strata](https://github.com/Niko1221/Strata) (`metal/kernels/`, commit `146df3c4`), MIT License,
Copyright (c) 2026 Niko1221 and the Strata contributors. The full license text is in
[`LICENSE-STRATA`](LICENSE-STRATA). Each file keeps a header naming its origin.

`kernels/tsm_gdn_prompt.metal` is ported from Strata's `metal/kernels/gdn_prompt.metal` (same commit and terms):
`gdn_pre`, `gdn_scan_r<4, 16>` and `gdn_post`, changed to read and write the recurrent state in ggml's gated delta net
layout, to use ggml's L2 norm (`x / max(|x|, eps)`), to write fp32 only, and to stage the conv history's new tail
(`tsm_gdn_hist_store`); its header lists the changes.
`kernels/tsm_moe_mm.metal` is ported from Strata's `metal/kernels/moe_mm.metal` (same commit and terms): the prompt
chunk's grouped expert GEMM on the Metal 4 tensor API (`mm_hist`, `mm_scan`, `mm_place`, `mm_clear`, `mm_gather`,
`mm_gu3`, `mm_down3`, `mm_combine`) with the Q2_0 decode, trimmed to those kernels and their Q2_0 instantiations; the
kernel bodies are unchanged and its header lists what was left out.
`kernels/tsm_moe_mm_ragged.metal` is ported from the same file: the grouped GEMM over 16-row subtiles (`mm_gu6`,
`mm_down6`) with the IQ2_XXS, IQ2_XS and IQ1_M decodes; its header lists the changes. `kernels/tsm_moe_formats.metal`
instantiates `moe.metal`'s kernels for DeepSeek V4.1 Flash 1214's formats; its IQ1_M decode is TensorSharp's.
`kernels/tsm_df_tail.metal` (the end of a DFlash2 draft) is TensorSharp's: the two top-k passes and the selector
kernel's structure follow Strata's `df2_topk_part`, `df2_topk_merge` and `df2_select`
(`metal/src/engine/msl/dflash2.metal`, same commit and terms), and the q5_K head uses the fragment mapping of Strata's
`df2_mma8` on ggml's own blocks; its header lists the changes.
`kernels/tsm_qsa_prompt.metal` (the attention over a QSA layer's chosen cells) is TensorSharp's own.

The rest of this directory is TensorSharp's own code under the repository's BSD-3-Clause license:
`tsm_moe.mm` / `tsm_moe.h` (the plan, the dispatch geometry, the integration with the tiered MoE seams and the
prompt-width nodes of ggml_metal's graphs), `kernels/tsm_moe_glue.metal` and `tsm_embed.cmake`. Two ideas in `tsm_moe.mm` follow
Strata's `metal/src/mtl_rt.mm` (same MIT terms): the seams' host turns on a shared event (`run_graph_seg`), and the
GPU keep-alive, whose spin kernel (`tsm_keepalive`) is Strata's `ka_spin` with its name changed. These ideas follow
[Splash](https://github.com/incoai/splash) (Apache License 2.0; no code of its was taken): a decode step's experts that are
in place run while the missing ones are read (`seams_release_held`), the read-ahead's small pieces that a step's own reads
overtake (`../ggml_ops_file_batches.cpp`), a prompt's experts read ahead of the pass that computes them, one layer
beyond it (`../ggml_ops_moe_prompt_stage.cpp`), the tiles of a prompt's routed experts (`kernels/tsg_prompt_experts.metal`):
one simdgroup's work each, weights decoded straight into the matrix unit's cooperative operand, the rows sorted by expert, a dense
shared expert in the routed ones' passes;
a delta-net layer's recurrence over a prompt in blocks of 16 rows whose products run on the matrix units, on halves
(`kernels/tsg_gdn_blocks.metal`), a prompt's hyper-connection write that norms its streams for the next read in the pass
that holds them (`kernels/tsg_step_rows.metal`), a prompt's attention whose neighbouring rows share a tile and all the cells
that any of them chose (`kernels/tsg_prompt_attn.metal`), the products of a few rows with a tile per matrix or expert and the activation
in the product's own pass (`kernels/tsg_few_rows.metal`), and a prompt's products of INT8 tiles, whose activations are rounded per group of
inputs, for dense matrices and for routed experts (`kernels/tsg_int8_rows.metal`, `kernels/tsg_int8_experts.metal`).
Two more follow [inferrax](https://github.com/erfanzar/inferrax) (MIT License, Copyright (c) 2026 Erfan Zare Chavoshi; no code of its
was taken): an index's scores in tiles of 64 rows and 64 blocks whose operands the matrix units read themselves, with each row's best
blocks told apart in threadgroup memory instead of sorted (`kernels/tsg_prompt_picks.metal`), and the n-gram layer of a prompt's rows
in one kernel behind its products, which Splash has as well (`kernels/tsg_step_ngram.metal`).
One follows [DwarfStar](https://github.com/antirez/ds4) (MIT License, Copyright (c) 2026 The ds4.c authors): a gated delta product's scan
over a prompt keeps the state in the registers of the SIMD groups, whose lanes split a head's keys, so that no step waits for memory or for a
barrier (`kernels/tsg_delta_product.metal`; `../tsg_cuda_delta_product.cu` does the same with warps, as DwarfStar's CUDA kernel does).

The kernels also read the i-quant grids and block structs of ggml's `ggml-common.h` (MIT), which the build
prepends from the unmodified upstream checkout in `ExternalProjects/ggml`.
