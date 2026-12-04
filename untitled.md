  
  
  
真正部署的动作：  
由于A53泡在FreeRTOS上，ONNX/TensorRT RUNTIME需要泡在linux上，所以部署最先的行动项：找厂家问有没有AI推理库-》如果没有需要自己开发（借助ai开发基础算子预计也比较快）:  
  
基本算子有（Conv2d、ConvTranspose、BatchNorm、ReLU、Linear、LayerNorm、Attention、Scatter、ScatterND）  
内存管理：A53 上没有 malloc 可用（内存只有 2.39 MiB），因此要自己实现静态内存池

量化：需要自己做 int8 量化，并写反量化算子

性能优化：需要用 NEON intrinsic 手写核心算子

