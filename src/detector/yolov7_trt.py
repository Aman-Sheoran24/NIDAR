"""TensorRT 10.x FP16 inference wrapper for YOLOv7-tiny, async via CUDA stream."""
from __future__ import annotations
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # noqa: F401

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


class YOLOv7TRT:
    def __init__(self, engine_path: str):
        with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        self.input_name = None
        self.output_names = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_name = name
            else:
                self.output_names.append(name)

        self.input_shape = tuple(self.engine.get_tensor_shape(self.input_name))
        self.context.set_input_shape(self.input_name, self.input_shape)

        self.host_buffers = {}
        self.device_buffers = {}
        for name in [self.input_name] + self.output_names:
            shape = tuple(self.context.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            host = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
            dev = cuda.mem_alloc(host.nbytes)
            self.host_buffers[name] = host
            self.device_buffers[name] = dev
            self.context.set_tensor_address(name, int(dev))

    def infer(self, input_array: np.ndarray) -> dict[str, np.ndarray]:
        np.copyto(self.host_buffers[self.input_name],
                  input_array.ravel().astype(self.host_buffers[self.input_name].dtype))
        cuda.memcpy_htod_async(self.device_buffers[self.input_name],
                               self.host_buffers[self.input_name], self.stream)
        self.context.execute_async_v3(stream_handle=self.stream.handle)
        out = {}
        for name in self.output_names:
            cuda.memcpy_dtoh_async(self.host_buffers[name],
                                   self.device_buffers[name], self.stream)
        self.stream.synchronize()
        for name in self.output_names:
            shape = tuple(self.context.get_tensor_shape(name))
            out[name] = self.host_buffers[name].reshape(shape).copy()
        return out

    def __del__(self):
        try:
            self.stream.synchronize()
        except Exception:
            pass
