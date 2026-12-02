# Roadmap

Directions without dates. None of this is part of the current release.

- **Vulkan GPU acceleration.** The goal is real GPU compute and VRAM tiering on Windows and Linux, so that AMD cards (such as the RX 7900 XT)
  and NVIDIA cards can accelerate `.vlt` inference without heavy vendor SDKs. Where it stands: an early Windows offload in development has been
  tested only on an Intel integrated GPU, where it was slower than the CPU. It has not been run on AMD or NVIDIA hardware, and VRAM tiering is
  not built.
- **Memory tiering and MoE models of about 120B.** The idea (working name `Strata`) is to combine hot experts in VRAM, system RAM and NVMe
  streaming, to run larger sparse MoE models locally within a tight memory budget. This is at the research stage: no model of that size has
  been run with Veltra.
- **Multi-token execution and agentic workflows.** Wider multi-token verification and MTP paths, and reliable tool calling for local coding and
  agent harnesses. Quality has to be shown along with speed: in our test, `--mtp` combined with `--moe-k 6` on Qwen3.6
  [lost quality](EXPERIMENTS.md#speed-gain-and-quality-cost-together).
