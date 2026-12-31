# The build context includes the pinned preview tree under step5-upstream.
ARG SINGLE=metainfer:single-p1
ARG COMPILER=lmsysorg/sglang@sha256:e48aa4d5616bcd0c6e817a91625b0664148b389be8d542fc987021ac8a0a2475
FROM ${COMPILER} AS libraries
WORKDIR /build
COPY models/step5/source/cuda/ ./
COPY models/step5/source/*.sha256 ./
RUN sha256sum -c cuda.sha256 && mkdir -p /k56-libs/srt/models /k56-libs/kernels/ops/attention/step5
# Keep the working directory and invoke nvcc directly as PID 1 for reproducible symbols.
RUN ["/usr/local/cuda/bin/nvcc", "-O3", "-arch=sm_120", "-std=c++17", "--shared", "-Xcompiler=-fPIC", "--cudart=shared", "-Xptxas=-v", "balance.cu", "-o", "/k56-libs/srt/models/step5_balance.so.cuda"]
RUN ["/usr/local/cuda/bin/nvcc", "-O3", "-gencode=arch=compute_120a,code=sm_120a", "-std=c++17", "--shared", "-Xcompiler=-fPIC", "--cudart=shared", "-Xptxas=-v", "warp_moe.cu", "-o", "/k56-libs/srt/models/warp_moe.so.cuda"]
RUN ["/usr/local/cuda/bin/nvcc", "-O3", "-gencode=arch=compute_120a,code=sm_120a", "-std=c++17", "--shared", "-Xcompiler=-fPIC", "--cudart=shared", "-Xptxas=-v", "tile.cu", "-o", "/k56-libs/srt/models/stream_moe.so.cuda"]
RUN ["/usr/local/cuda/bin/nvcc", "-O3", "-gencode=arch=compute_120a,code=sm_120a", "-std=c++17", "--shared", "-Xcompiler=-fPIC", "--cudart=shared", "-Xptxas=-v", "route.cu", "-o", "/k56-libs/srt/models/route.so.cuda"]
RUN ["/usr/local/cuda/bin/nvcc", "-O3", "-gencode=arch=compute_120a,code=sm_120a", "-std=c++17", "--shared", "-Xcompiler=-fPIC", "--cudart=shared", "-Xptxas=-v", "direct_fp8.cu", "-o", "/k56-libs/kernels/ops/attention/step5/direct_fp8.so.cuda"]
RUN ["/usr/local/cuda/bin/nvcc", "-O3", "-gencode=arch=compute_120a,code=sm_120a", "-std=c++17", "--shared", "-Xcompiler=-fPIC", "--cudart=shared", "-Xptxas=-v", "index_fp8.cu", "-o", "/k56-libs/kernels/ops/attention/step5/index_fp8.so.cuda"]
# Keep the standalone warp library at 96 rows. Only the stream build needs 104.
RUN sed -i 's/m<=64?512:768/m<=64?512:m<=96?768:832/' tile.cu && \
    sed -i 's/MAX_M=96/MAX_M=104/' warp_moe.cu && \
    echo '8fbe8bc450f409ff36c05a336f8315d978c5f50cc343b4da38cc292ed2b43027  tile.cu' | sha256sum -c - && \
    echo 'ea3039e2046265d9d4b907ae7e5e2a5cbebe3f4b6cdd118e2a345f2bae502501  warp_moe.cu' | sha256sum -c -
RUN ["/usr/local/cuda/bin/nvcc", "-std=c++17", "-O3", "-gencode", "arch=compute_120a,code=sm_120a", "--shared", "-Xcompiler=-fPIC", "tile.cu", "-o", "/k56-libs/srt/models/stream_moe_c26.so.cuda"]
RUN cd /k56-libs && sha256sum -c /build/libs.sha256

FROM ${SINGLE}
WORKDIR /app
COPY profiles/step5.json profiles/
COPY --exclude=build_inputs.txt models/step5/ models/step5/
RUN --mount=from=libraries,source=/k56-libs,target=/libraries \
    --mount=type=bind,source=step5-upstream,target=/inputs \
    test -s /runtimes/native/upstream.json && PYTHONPATH=/app /usr/bin/python3 -B \
      /app/models/step5/build.py install --inputs /inputs --libraries /libraries
