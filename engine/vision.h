// Qwen4-VL vision tower (mmproj sidecar `*.visual.vlt`): patch conv -> 27 ViT blocks (2x2-block order,
// learned pos-emb interpolation, 4-section M-RoPE) -> post-LN -> 2x2 spatial-merge MLP -> [ntok][2048]
// image embeddings that replace the <|image_pad|> token embeddings at prefill.
//
// Semantics mirror llama.cpp v1.1.1 tools/mtmd/models/qwen3vl.cpp (projector qwen3vl_merger) 1:1:
//   - image patch embed = conv2d(W0) + conv2d(W1) on the same frame (Conv3d k=(2,16,16) taps),
//   - smart_resize = mtmd calc_size_preserved_ratio (factor 32, round-half-even, min/max pixels),
//   - resize = Pillow-style fixed-point separable bicubic (a=-0.5, uint8 between passes),
//   - positions per patch in 2x2-block order, sections [y, x] (theta resets per section, freq 10000^(-j/18)),
//   - attention scale 1/sqrt(72), LayerNorm eps 1e-6 (biased var), GELU tanh, merger concat [p00|p01|p10|p11].
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace lb {

class LbtFile;
class ThreadPool;

// Input limits for one image. They bound what an API request can make the server allocate.
constexpr int kVisionMaxSide = 16384;
constexpr long long kVisionMaxPixels = 64LL << 20;
constexpr int kVisionMaxAspect = 200;
constexpr int kVisionMaxImagesPerRequest = 8;

struct VisionPreprocess {
    int factor = 32;                    // patch * spatial_merge
    long long min_pixels = 8 * 1024;    // mtmd set_limit_image_tokens(8, 4096) * (16*16*2*2)
    long long max_pixels = 4096 * 1024;
    bool round_half_even = true;        // Python round() / std::nearbyint
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float std[3] = {0.5f, 0.5f, 0.5f};
};

struct VisionCfg {
    int depth = 0, hidden = 0, intermediate = 0, heads = 0, head_dim = 0;
    int patch = 16, merge = 2, out_hidden = 0, pos_table = 48;
    float ln_eps = 1e-6f, rope_theta = 10000.f;
    int image_token_id = 248056, vision_start_id = 248053, vision_end_id = 248054;
    VisionPreprocess pp;
    bool valid() const {
        return depth > 0 && hidden == 1152 && intermediate == 4304 && heads == 16 && head_dim == 72 &&
               merge == 2 && out_hidden == 2048 && patch == 16;
    }
};

// smart_resize (llama.cpp mtmd qwen3vl image path): round-half-even to a multiple of `factor`,
// then beta-scaled floor/ceil clamp into [min_pixels, max_pixels]. false when the size is unusable.
bool vision_smart_resize(int w, int h, const VisionPreprocess& pp, int* ow, int* oh);
// image tokens (merged grid cells) an image of w x h pixels becomes; 0 when invalid.
int vision_image_tokens(int w, int h, const VisionPreprocess& pp);

// Decode an image file / memory blob to interleaved RGB u8 (stb_image: png/jpeg/bmp/...).
bool vision_load_image_file(const std::string& path, std::vector<uint8_t>* rgb, int* w, int* h, std::string* err);
bool vision_load_image_mem(const uint8_t* data, size_t n, std::vector<uint8_t>* rgb, int* w, int* h, std::string* err);

class VisionEncoder {
public:
    ~VisionEncoder();
    // Loads vis.* tensors + the meta "vision" block from a sidecar .vlt. false + *err when incomplete.
    bool load(const LbtFile& f, std::string* err);
    const VisionCfg& cfg() const { return cfg_; }
    int image_tokens(int w, int h) const;

    // Full path: interleaved RGB u8 [h][w][3] -> resize+normalize -> ViT -> [ntok * out_hidden] f32.
    bool encode(const uint8_t* rgb, int w, int h, std::vector<float>* out, std::string* err);
    // Preprocessing only (parity harness): resize+normalize -> channel-planar f32 [3][th][tw] in [-1, 1].
    bool prep(const uint8_t* rgb, int w, int h, std::vector<float>* norm_chw, int* tw, int* th, std::string* err);
    // ViT core on preprocessed pixels (parity harness: identical input for reference implementations).
    // norm_chw: [3][th][tw] f32; out: [ntok * out_hidden]; th/tw must be multiples of 32.
    bool encode_norm(const float* norm_chw, int tw, int th, std::vector<float>* out, std::string* err);

    void set_threads(int n) { threads_ = n; }
    int last_threads() const { return last_threads_; }   // threads actually used by the last encode (for diagnostics)

private:
    struct Blk {
        const float* ln1_w = nullptr;
        const float* ln1_b = nullptr;
        const float* ln2_w = nullptr;
        const float* ln2_b = nullptr;
        const uint8_t* qkv_w = nullptr;  // bf16 flat [out=3456][in=1152] (y = x @ W^T)
        const float* qkv_b = nullptr;
        const uint8_t* o_w = nullptr;    // bf16 flat [1152][1152] [out][in]
        const float* o_b = nullptr;
        const uint8_t* up_w = nullptr;   // bf16 flat [out=4304][in=1152]
        const float* up_b = nullptr;
        const uint8_t* down_w = nullptr; // bf16 flat [out=1152][in=4304]
        const float* down_b = nullptr;
        // f32 k-major copies (converted + transposed once at load; the GEMM kernel reads Wt[k][m] contiguously).
        // bf16->f32 is lossless (bf16 = top 16 bits of f32), so this changes no numerics beyond summation order.
        std::vector<float> qkv_wt;   // panel-packed [out/16][in][16] (see pack_w_panel)
        std::vector<float> o_wt;     // [1152][1152]
        std::vector<float> up_wt;    // [1152][4304]
        std::vector<float> down_wt;  // [4304][1152]
    };
    VisionCfg cfg_;
    int threads_ = 0;   // 0 = default (physical cores via ThreadPool)
    int last_threads_ = 0;
    // weights (pointers into the mmap'd sidecar; bf16 tensors stay uint16)
    const float* patch_w0_ = nullptr;  // f32 [16][16][3][1152]
    const float* patch_w1_ = nullptr;
    const float* patch_b_ = nullptr;
    const float* pos_ = nullptr;         // f32 flat [pos=2304][c=1152] (PyTorch [pos][c])
    const float* post_ln_w_ = nullptr;
    const float* post_ln_b_ = nullptr;
    const uint8_t* mm0_w_ = nullptr;     // bf16 [4608][4608]
    const float* mm0_b_ = nullptr;
    const uint8_t* mm2_w_ = nullptr;     // bf16 [4608][2048]
    const float* mm2_b_ = nullptr;
    std::vector<float> mm0_wt_;          // panel-packed [out/16][in][16] (load-time converted)
    std::vector<float> mm2_wt_;          // f32 [4608][2048] k-major
    std::vector<Blk> blks_;
    std::vector<float> wsum_;            // f32 fused patch conv [16][16][3][1152]
    std::vector<uint8_t> img_u8_;        // scratch: resized u8
    std::vector<float> norm_;            // scratch: normalized planar
    std::vector<float> patch_, seq_, x_, h_, qkv_, qp_, kp_, vp_, kpt_, vpt_, att_, o_, up_, dn_, posv_, cosv_, sinv_, py_, px_, fc_buf_;
    bool prepared_ = false;
};

}  // namespace lb