import time

from WSVAD.KG.cluster0 import get_cluster, get_scene_cluster
# from WSVAD.KG.cluster import get_cluster
from WSVAD.KG.cluster2kg import cluster_test, cluster_all_test
from WSVAD.KG.knowledge_graph import clean_all, init_anything
from WSVAD.stage1.dataset import gen_fusion_dataset_dataloader
from WSVAD.stage2.dataset2 import gen_fusion_dataset_dataloader_2
from stage1.main import main
from stage2.main2 import main2
from WSVAD.stage1.args import init_parser

# 初始化解析器

parser = init_parser()

# 解析参数
args = parser.parse_args()

if __name__ == '__main__':
    stage2_id = 0
    flag2 = 0
    initial_epochs_1 = 30
    initial_epochs_2 = 15
    rounds = 100

    initial_lr1 = 5e-3
    initial_weight_decay1 = 5e-5
    initial_lr2 = 5e-6
    initial_weight_decay2 = 5e-8

    _, _, _, train_nloader, train_aloader, test_loader = gen_fusion_dataset_dataloader()
    for i in range(rounds):
        epochs_1 = int(initial_epochs_1)
        epochs_2 = initial_epochs_2
        print(f"=====第{i + 1}次训练=====")
        if i%2 == 0 and i != 0:
            initial_lr1 = initial_lr1 * 0.5
            initial_weight_decay1 = initial_weight_decay1 * 0.5
            initial_lr2 = initial_lr2 * 0.5
            initial_weight_decay2 = initial_weight_decay2 * 0.5
        elif i%2 == 1:
            initial_lr1 = initial_lr1 * 0.2
            initial_weight_decay1 = initial_weight_decay1 * 0.2
            initial_lr2 = initial_lr2 * 0.2
            initial_weight_decay2 = initial_weight_decay2 * 0.2
        stage1_id, flag1 = main(
            epochs=epochs_1, auc_2=stage2_id, flag2=flag2,
            lr=initial_lr1, weight_decay=initial_weight_decay1,
            train_nloader=train_nloader, train_aloader=train_aloader, test_loader=test_loader,
            checkpoint_id=stage2_id + epochs_1)
        pose_num, dataset_input, loader_input = get_cluster(stage1_id, flag1)
        if args.dataset == 'UFSR':
            get_scene_cluster(40)
            clean_all()
            init_anything(scene=40, pose=pose_num)
            cluster_all_test(stage1_id, flag1, dataset_input, loader_input)
        else:
            clean_all()
            init_anything(scene=400, pose=pose_num)
            cluster_test(stage1_id, flag1, dataset_input, loader_input)
        datasets, dataset_a, dataset_t, loaders, loader_a, loader_t = gen_fusion_dataset_dataloader_2(
            auc_1=stage1_id, flag1=flag1)
        stage2_id, flag2 = main2(
            epochs=epochs_2, auc_1=stage1_id, flag1=flag1,
            lr=initial_lr2, weight_decay=initial_weight_decay2,
            datasets=datasets, dataset_a=dataset_a, dataset_t=dataset_t,
            loaders=loaders, loader_a=loader_a, loader_t=loader_t,
            checkpoint_id=stage1_id + epochs_2, evaluate=(i == rounds - 1))
