"""Build a TensorRT engine from an ONNX file (FP16 by default)."""
import argparse

import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.INFO)


def build(onnx, engine_out, fp16=True, workspace_gb=3):
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)
    with open(onnx, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            raise RuntimeError("ONNX parse failed")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("FP16 enabled")
    serialized = builder.build_serialized_network(network, config)
    with open(engine_out, "wb") as f:
        f.write(serialized)
    print(f"engine -> {engine_out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--workspace", type=int, default=3)
    a = ap.parse_args()
    build(a.onnx, a.engine, a.fp16, a.workspace)
