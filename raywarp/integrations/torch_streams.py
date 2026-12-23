"""CUDA stream order between Torch and Warp, for the adapters whose simulator reads and writes Torch
tensors (mjlab, Isaac Lab)."""

from __future__ import annotations

import torch
import warp as wp


def consume_torch(device: wp.Device) -> wp.Stream | None:
  """Orders the device's Warp stream after Torch's current stream, the producer of what is rendered;
  returns that Warp stream (None on CPU)."""
  if not device.is_cuda:
    return None
  consumer = wp.get_stream(device)
  producer = torch.cuda.current_stream(torch.device(str(device)))
  if producer.cuda_stream != consumer.cuda_stream:
    consumer.wait_stream(wp.stream_from_torch(producer))
  return consumer


def publish_torch(device: wp.Device) -> None:
  """Orders Torch's current stream, the consumer of the images, after the device's Warp stream: they
  are complete when Torch's next kernels read them."""
  if not device.is_cuda:
    return
  producer = wp.get_stream(device)
  consumer = torch.cuda.current_stream(torch.device(str(device)))
  if producer.cuda_stream != consumer.cuda_stream:
    consumer.wait_stream(wp.stream_to_torch(producer))
