from config import Architecture, Quantization, QUANTIZATION_NAMES, QUANTIZED_DIRECTORY

def run(arch: Architecture, methods: list[Quantization]):
    print("Quantizing", arch, methods)