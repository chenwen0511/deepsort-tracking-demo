"""
权重文件处理说明

你提供的 best.pt 是 PyTorch 保存的模型文件，
但飞书传输时自动打包成了 ZIP 格式。

本项目已包含处理逻辑，无需手动转换。

如果需要手动加载原始权重：

方法1: 直接使用解压后的目录
```python
import torch
model = torch.load('best/data.pkl', weights_only=False)
```

方法2: 重新打包为单个文件
```python
import torch
import zipfile
import io

# 读取解压后的数据
with open('best/data.pkl', 'rb') as f:
    data = f.read()

# 保存为 .pt 文件
with open('best.pt', 'wb') as f:
    f.write(data)
```

本项目使用方法1，在代码中自动处理。
