
一、安装

创建虚拟环境，指定python版本3.10，因为mmcv官方测试过的最高版本是3.10

```bash
$ conda create --name SOD-DETR python=3.10  
$ conda activate SOD-DETR
```

安装cuda 11.8 支持的最新pytorch，因为我的机器上安装的是cuda 11.8

```bash
$ pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu118
```

需要注意numpy和opencv-python的版本：

```bash
$ pip install numpy==1.26.4 
$ pip install opencv-python==4.10.0.82 
```

编译安装 mmengine

```bash
$ git clone https://github.com/open-mmlab/mmengine.git
$ cd mmengine
$ pip install -r requirements.txt
$ pip install build wheel setuptools #安装打包工具
```

这一步会在 `dist/` 下生成两个文件：

* `mmengine-*.tar.gz`
* `mmengine-*.whl` ✅

安装生成的 `.whl`

```bash
$ pip install dist/mmengine-*.whl
```

验证是否安装成功

```bash
$ python -c "import mmengine; print(mmengine.__version__)"
```

编译安装 mmcv-2.1.0，这已经是最高支持了

```bash
$ cd ../
$ wget https://github.com/open-mmlab/mmcv/archive/refs/tags/v2.1.0.zip
$ unzip mmcv-2.1.0.zip
$ cd mmcv-2.1.0
$ MMCV_WITH_OPS=1 FORCE_CUDA=1 python setup.py bdist_wheel
```

安装生成的.whl

```bash
$ pip install dist/mmcv-2.1.0-cp310-cp310-linux_x86_64.whl  
```

验证是否安装成功

```bash
$ python -c "import mmcv; print(mmcv.__version__)"
```

安装本仓库的mmdet

```bash
$ cd ../
$ pip install -e . -v   
```
