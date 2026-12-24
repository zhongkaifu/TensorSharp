# TensorSharp Metal kernels (tsm): third-party code

`kernels/quant.metal`, `kernels/units.metal` and `kernels/moe.metal` are copied unchanged from
[Strata](https://github.com/Niko1221/Strata) (`metal/kernels/`, commit `146df3c4`), MIT License,
Copyright (c) 2026 Niko1221 and the Strata contributors. The full license text is in
[`LICENSE-STRATA`](LICENSE-STRATA). Each file keeps a header naming its origin.

`kernels/tsm_gdn_prompt.metal` is ported from Strata's `metal/kernels/gdn_prompt.metal` (same commit and terms):
`gdn_pre`, `gdn_scan_r<4, 16>` and `gdn_post`, changed to read and write the recurrent state in ggml's gated delta net
layout, to use ggml's L2 norm (`x / max(|x|, eps)`), to write fp32 only, and to stage the conv history's new tail
(`tsm_gdn_hist_store`); its header lists the changes. `kernels/tsm_hc_prompt.metal` (the hyper-connection mix and
scatter passes) is TensorSharp's, written after Strata's `gr_epi_up` and `gr_norm_h` (`metal/kernels/prompt.metal`).
`kernels/tsm_moe_mm.metal` is ported from Strata's `metal/kernels/moe_mm.metal` (same commit and terms): the prompt
chunk's grouped expert GEMM on the Metal 4 tensor API (`mm_hist`, `mm_scan`, `mm_place`, `mm_clear`, `mm_gather`,
`mm_gu3`, `mm_down3`, `mm_combine`) with the Q2_0 decode, trimmed to those kernels and their Q2_0 instantiations; the
kernel bodies are unchanged and its header lists what was left out.
`kernels/tsm_moe_mm_ragged.metal` is ported from the same file: the grouped GEMM over 16-row subtiles (`mm_gu6`,
`mm_down6`) with the IQ2_XXS, IQ2_XS and IQ1_M decodes; its header lists the changes. `kernels/tsm_moe_formats.metal`
instantiates `moe.metal`'s kernels for DeepSeek V4.1 Flash 1214's formats; its IQ1_M decode is TensorSharp's.
`kernels/tsm_hc_read.metal` (the fused hyper-connection read) is TensorSharp's, after Strata's `gr_norm_h`,
`gr_epi_down` and `gemm_hc_up` (`metal/kernels/prompt.metal`) and `gemm_f16` (`metal/kernels/dense_mm.metal`), same
commit and terms: the two GEMM bodies follow Strata's, the norm, the epilogue and the dequantization kernels are
TensorSharp's, and its header lists the changes.
`kernels/tsm_df_tail.metal` (the end of a DFlash2 draft) is TensorSharp's: the two top-k passes and the selector
kernel's structure follow Strata's `df2_topk_part`, `df2_topk_merge` and `df2_select`
(`metal/src/engine/msl/dflash2.metal`, same commit and terms), and the q5_K head uses the fragment mapping of Strata's
`df2_mma8` on ggml's own blocks; its header lists the changes.
`kernels/tsm_qsa_prompt.metal` (the QSA cell selection and attention) is TensorSharp's own; `kernels/tsm_qsa_attn_mm.metal`
(the attention on the Metal 4 tensor API) is TensorSharp's, structured after ggml's `kernels/fa_tensor.metal` (MIT) with
the query heads as rows as in Strata's `qsa_attn_mm`.

The rest of this directory is TensorSharp's own code under the repository's BSD-3-Clause license:
`tsm_moe.mm` / `tsm_moe.h` (the plan, the dispatch geometry, the integration with the tiered MoE seams and the
prompt-width device operations on ggml-metal's command queue), `kernels/tsm_moe_glue.metal` and `tsm_embed.cmake`. Two ideas in `tsm_moe.mm` follow
Strata's `metal/src/mtl_rt.mm` (same MIT terms): the seams' host turns on a shared event (`run_graph_seg`), and the
GPU keep-alive, whose spin kernel (`tsm_keepalive`) is Strata's `ka_spin` with its name changed. Four ideas follow
[Splash](https://github.com/incoai/splash) (Apache License 2.0; no code of its was taken): a decode step's experts that are
in place run while the missing ones are read (`seams_release_held`), the read-ahead's small pieces that a step's own reads
overtake (`../ggml_ops_file_batches.cpp`), a prompt's experts read ahead of the pass that computes them, one layer
beyond it (`../ggml_ops_moe_prompt_stage.cpp`), and the tiles of a prompt's routed experts (`kernels/tsg_prompt_experts.metal`):
one simdgroup's work each, weights decoded straight into the matrix unit's cooperative operand, the rows sorted by expert.

The kernels also read the i-quant grids and block structs of ggml's `ggml-common.h` (MIT), which the build
prepends from the unmodified upstream checkout in `ExternalProjects/ggml`.
