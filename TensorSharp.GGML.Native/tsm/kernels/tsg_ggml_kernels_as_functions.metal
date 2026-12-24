// The ggml-metal kernel files embedded after this line are read as function templates: a TensorSharp kernel calls ggml's own,
// unmodified arithmetic for each of several sequences (tsg_decode_attn.metal, which ends it).
#define kernel static inline
