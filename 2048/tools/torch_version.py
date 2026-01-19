import torch

print()
print('[Torch/CUDA]')
print(f' Torch version : {torch.__version__}')
print(f'CUDA available : {torch.cuda.is_available()}')
print(f'  CUDA version : {torch.version.cuda}')
print(f' cudnn version : {torch.backends.cudnn.version()}')
# print(f'      GPU Name: {torch.cuda.get_device_name(0)}')

device = torch.cuda.current_device()
props = torch.cuda.get_device_properties(device)

print()
print('[CUDA device]')
print(f'         Name : {props.name}')
print(f'    Device ID : {device}')
print(f'     SM count : {props.multi_processor_count}')
print(f'    Total mem : {props.total_memory / (1024**3):.2f} GB')
print(f'  Compute cap : {props.major}.{props.minor}')

free_mem, total_mem = torch.cuda.mem_get_info()

print()
print('[Memory]')
print(f'   Free : {free_mem / (1024**3):.2f} GB')
print(f'  Total : {total_mem / (1024**3):.2f} GB')

print()
print()
