import torch.optim as optim
import torch
import os
import random
import numpy as np
from WSVAD.stage1.dataset import gen_fusion_dataset_dataloader
from WSVAD.stage1.fusion import Model
# from stage1.fusion_nopath import Model
from WSVAD.stage1.train import train
from WSVAD.stage1.args import init_parser

# 初始化解析器
# from WSVAD.stage1.train_baocun import shuffle_and_cycle

parser = init_parser()

# 解析参数
args = parser.parse_args()


def setup_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # cpu
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  #并行gpu


setup_seed(int(42))  # 1577677170  2023

def main(epochs = 0,auc_2=0,flag2=0,lr=0.001, weight_decay=0.0005,train_nloader = None, train_aloader=None, test_loader = None, checkpoint_id=None):
    if lr == 0:
        lr = args.lr
    if weight_decay == 0:
        weight_decay = args.weight_decay
    device = torch.device("cuda:0")  # 将 torch.Tensor 分配到的设备的对象
    if train_nloader is None or train_aloader is None:
        _, _, _, train_nloader, train_aloader, test_loader = gen_fusion_dataset_dataloader()

    # 检查计算机上的可用 CUDA 设备数量
    device_count = torch.cuda.device_count()
    if device_count < 1:
        raise RuntimeError("No CUDA devices available on this machine.")

    model = Model().to(device)

    name = f'{args.supervise}|{args.dataset}'

    if auc_2 != 0:
        checkpoints = f'{args.WSVAD}stage{flag2}/ckpt/{name}/model'+'{:.5f}.pkl'.format(auc_2)
        # checkpoints = '/home/liuxinyu/PycharmProjects/VAD/DecoVAD/exp/Weakly_UB_78.4_82.4.pkl'  # ROC-AUC: 0.7426, AP: 0.2033, sigma:8
        # checkpoints = '/home/liuxinyu/PycharmProjects/VAD/DecoVAD/exp/Weakly_UB_78.4_82.4.pkl'  # ROC-AUC: 0.7426, AP: 0.2033, sigma:8
        checkpoint = torch.load(checkpoints)

        model.load_state_dict(checkpoint)
        for param in model.parameters():
            param.requires_grad = True

    optimizer = optim.Adam(model.parameters(),
                            lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.8)
    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)

    os.makedirs(f'{args.WSVAD}stage1/ckpt/{name}', exist_ok=True)

    if epochs == 0:
        epochs = args.max_epoch
    if epochs < 1:
        raise ValueError("Expected a positive epoch count")
    for epoch in range(epochs):
        avg_loss = train(train_nloader, train_aloader, model, args.batch_size, optimizer, device)
        scheduler.step()
    checkpoint_id = epochs if checkpoint_id is None else checkpoint_id
    path = f'{args.WSVAD}stage1/ckpt/{name}/model{checkpoint_id:.5f}.pkl'
    torch.save(model.state_dict(), path)
    print(f'Saved checkpoint: {path}')
    return checkpoint_id, 1


if __name__ == '__main__':
    main()


