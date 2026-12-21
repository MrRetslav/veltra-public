// Vision probe: load the *.visual.vlt sidecar, encode one image, print stats, optional raw f32 dump.
// usage: veltra-vision-probe <visual.vlt> <image.(png|jpg|...)> [out.f32]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "lbt_model.h"
#include "vision.h"

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <visual.vlt> <image> [out.f32]\n", argv[0]);
        return 1;
    }
    lb::LbtFile f;
    std::string err;
    if (!f.open(argv[1], &err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    lb::VisionEncoder enc;
    if (!enc.load(f, &err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    const auto& c = enc.cfg();
    std::fprintf(stderr, "cfg: depth=%d hidden=%d inter=%d heads=%dx%d out=%d img_tok=%d\n",
                 c.depth, c.hidden, c.intermediate, c.heads, c.head_dim, c.out_hidden, c.image_token_id);

    std::vector<uint8_t> rgb;
    int w = 0, h = 0;
    if (!lb::vision_load_image_file(argv[2], &rgb, &w, &h, &err)) { std::fprintf(stderr, "image: %s\n", err.c_str()); return 1; }
    std::fprintf(stderr, "image: %dx%d -> %d tokens\n", w, h, enc.image_tokens(w, h));

    std::vector<float> out;
    if (!enc.encode(rgb.data(), w, h, &out, &err)) { std::fprintf(stderr, "encode: %s\n", err.c_str()); return 1; }
    double sum = 0, sum2 = 0, mn = 1e30, mx = -1e30;
    long bad = 0;
    for (float v : out) {
        if (!std::isfinite(v)) { bad++; continue; }
        sum += v; sum2 += (double)v * v;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    const double n = (double)out.size() - bad;
    const double mean = n > 0 ? sum / n : 0.0;
    const double std_ = n > 1 ? std::sqrt(std::max(0.0, sum2 / n - mean * mean)) : 0.0;
    std::fprintf(stderr, "out: %zu floats (%dx%zu) mean=%.6f std=%.6f min=%.6f max=%.6f nonfinite=%ld\n",
                 out.size(), c.out_hidden, out.size() / c.out_hidden, mean, std_, mn, mx, bad);
    if (argc > 3) {
        FILE* o = std::fopen(argv[3], "wb");
        if (!o) { std::fprintf(stderr, "cannot write %s\n", argv[3]); return 1; }
        std::fwrite(out.data(), 4, out.size(), o);
        std::fclose(o);
        std::fprintf(stderr, "wrote %s\n", argv[3]);
    }
    return bad ? 2 : 0;
}