# CUDA support headers

These four support headers accompany the vendored MiniTorch CUDA kernels.
They were restored from this project's author's local `llmsys_hw4/src/includes`
checkout because the original vendoring copied the `.cu` files without the
headers required by softmax and layer normalization. `block_reduce.h` depends
on `common.h`, which also depends on `cuda_util.h`.

The files are copied unchanged, including the LightSeq/TurboTransformers
copyright attribution in `block_reduce.h`. They must travel with the `.cu`
sources when preparing a clean GPU checkout.
