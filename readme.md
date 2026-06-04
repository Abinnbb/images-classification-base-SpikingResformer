# SpikingResformer: Bridging ResNet and Vision Transformer in Spiking Neural Networks

## Installing Dependencies

```bash
pip install torch==2.1.1+cu118 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

pip3 install tensorboard thop spikingjelly==0.0.0.0.14 cupy-cuda11x timm
```
numpy==1.22.0
### 1. 激活环境
conda activate spiking

### 2. 清除干扰的环境变量
unset LD_LIBRARY_PATH
unset PYTHONPATH

### 3. 将Conda环境的库路径设为最高优先级
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

### 4. 测试导入torch
python -c "import torch; print('Success! Torch version:', torch.__version__)"

## Usage

### Experiments on ImageNet
省略

Pretrained checkpoints: [here](https://drive.google.com/drive/folders/1sAFHKF9QZC2P0aSoC9bdLqgW8TfLjFSC?usp=sharing)


### Transfer Learning

Run the following command to transfer the pretrained SpikingResformer-S to CIFAR10

```bash
python \
main.py \
    -c configs/transfer/cifar10.yaml \
    --data-path cifar-10-batches-py \
    --output-dir output/cifar10_1 \
    --transfer checkpoint/spikingresformer_s.pth 
```


python main_with_fashionmnist.py \
  -c configs/transfer/fashionmnist.yaml \
  --data-path FashionMNIST \
  --output-dir output/fashionmnist \
  --transfer checkpoint/spikingresformer_s.pth

Experimental setups on other datasets can be found in `configs/transfer`.

### test
```bash
python main.py \
  -c configs/transfer/cifar10.yaml \
  --data-path cifar-10-batches-py \
  --output-dir ./logs/transfer/cifar10 \
  --resume output/cifar10_1/checkpoint_max_acc1.pth \
  --test-only

python main_with_fashionmnist.py \
  -c configs/transfer/fashionmnist.yaml \
  --data-path FashionMNIST \
  --output-dir ./logs/transfer/fashionmnist \
  --resume output/fashionmnist/checkpoint_max_acc1.pth \
  --test-only
```
### Direct Training

Run the following command to directly train SpikingResformer-Ti* on CIFAR10

```bash
python \
main.py \
    -c configs/direct_training/cifar10.yaml \
    --data-path  \
    --output-dir output/cifar10_d \
    ;
```

Experimental setups on other datasets can be found in `configs/direct_training`.

### 可视化
```bash
python visualize_cls.py \
  --dataset CIFAR10 \
  --data-path cifar-10-batches-py \
  --ckpt output/cifar10_1/checkpoint_max_acc1.pth \
  --model spikingresformer_s \
  --T 4 \
  --input-size 128 \
  --batch-size 128 \
  --num-images 16 \
  --outdir ./figures_vis

python visualize_cls.py \
  --dataset FashionMNIST \
  --data-path FashionMNIST \
  --ckpt output/fashionmnist/checkpoint_max_acc1.pth \
  --model spikingresformer_s \
  --T 4 \
  --input-size 128 \
  --batch-size 128 \
  --num-images 16 \
  --outdir ./figures_vis

  python visualize_cls_only.py \
  --dataset CIFAR10 \
  --data-path ./datasets \
  --ckpt checkpoint_max_acc1.pth \
  --model spikingresformer_s \
  --T 4 \
  --input-size 128 \
  --batch-size 128 \
  --num-images 16 \
  --outdir ./figures_vis
```


## Citation

```bibtex
@inproceedings{shi2024spikingresformer,
    title={SpikingResformer: Bridging ResNet and Vision Transformer in Spiking Neural Networks}, 
    author={Shi, Xinyu and Hao, Zecheng and Yu, Zhaofei},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    year={2024}
}
```
