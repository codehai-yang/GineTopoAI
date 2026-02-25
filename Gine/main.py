# 导入随机数模块，用于数据划分和实验可重现性
import random
# 导入PyTorch深度学习框架核心模块
import torch
# 导入PyTorch神经网络模块
import torch.nn as nn
# 从PyTorch Geometric库导入图数据结构和加载器
from torch_geometric.loader import DataLoader
# 导入操作系统接口模块
import os
# 从自定义模块导入图数据加载函数
from load_graphs_from_json import load_graphs_from_json
# 从自定义模块导入数据生成函数
from generate_data import generate_data
# 从自定义模块导入GINE分类器模型
from GINEClassifier import GINEClassifier
# 从自定义模块导入训练和评估函数
from train_and_evaluate import train_epoch_amp, evaluate
from ShardedGraphDataset import ShardedGraphDataset
import time

# ==================== 5. 主程序入口 ====================
if __name__ == "__main__":  # 程序入口点，确保模块被直接运行时才执行

    # ========== 配置参数（可根据需要修改） ==========
    data_dir = "data"                               # 数据存放目录
    base_json_file = os.path.join(data_dir, "sample_graphs.json")  # 基础JSON文件名（用于分片）
    num_samples = 10240                          # 总样本数（此处设定为5万）
    samples_per_file = 1024                         # 每个JSON文件包含的样本数
    seed = 42                                        # 随机种子，保证可重现性
    # ================================================

    # 数据准备阶段：检查处理后的分片数据文件是否存在
    # 查找所有分片的processed_data文件
    processed_files = []
    index = 1
    while True:
        candidate = os.path.join(data_dir, f"processed_data_{index}.pt")
        
        if os.path.exists(candidate):
            processed_files.append(candidate)
            index += 1
        else:
            break
    
    if processed_files:
        print(f"找到 {len(processed_files)} 个已处理的数据文件，直接加载...")
    else:
        # 检查是否存在第一个分片文件（用于判断原始数据是否已生成）
        first_shard = os.path.join(data_dir, "sample_graphs_1.json")
        if os.path.exists(first_shard):
            print("发现分片JSON文件，开始加载并转换为分片processed_data文件...")
        else:
            # 未找到任何数据，调用生成函数创建分片JSON
            print("未找到任何数据文件，开始生成原始数据...")
            start_gen = time.time()
            generate_data(base_json_file, num_samples=num_samples,
                          seed=seed, samples_per_file=samples_per_file)
            end_gen = time.time()
            print(f"数据生成完成，耗时 {(end_gen - start_gen):.2f} 秒")

        # 加载所有分片JSON并生成对应的processed_data文件
        start_load = time.time()
        print("正在加载图数据并转换为PyG格式...")
        load_graphs_from_json(base_json_file)   # 该函数会自动处理分片并保存对应的processed_data文件
        end_load = time.time()
        print(f"数据加载与转换完成，耗时 {(end_load - start_load):.2f} 秒")

        # 重新扫描处理后的文件
        processed_files = []
        index = 1
        while True:
            candidate = os.path.join(data_dir, f"processed_data_{index}.pt")

            if os.path.exists(candidate):
                processed_files.append(candidate)
                index += 1
            else:
                break

        print(f"processed_files 长度：{len(processed_files)}")

    # 首先需要知道总样本数，以便划分索引。可以通过快速加载一个分片获取长度（但为了准确，这里遍历所有分片）
    total_samples = 0
    for pf in processed_files:
        data = torch.load(pf, weights_only=False)
        total_samples += len(data)
    print(f"总共 {total_samples} 个图样本")

    # 生成全局索引列表并随机打乱用于划分
    all_indices = list(range(total_samples))
    random.seed(seed)
    random.shuffle(all_indices)
    n_train = int(0.8 * total_samples)
    n_val = int(0.1 * total_samples)
    train_indices = all_indices[:n_train]
    val_indices = all_indices[n_train:n_train+n_val]
    test_indices = all_indices[n_train+n_val:]


    # 创建训练、验证、测试数据集
    train_dataset = ShardedGraphDataset(processed_files, indices=train_indices, seed=seed)

    # 获取累积大小和分片大小（用于后续排序）
    cumulative_sizes = train_dataset.cumulative_sizes
    shard_sizes = train_dataset.shard_sizes

    # 定义排序函数（将索引按分片顺序排列）
    def sort_indices_by_shard(indices, cumulative_sizes, shard_sizes):
        def find_shard(global_idx):
            lo, hi = 0, len(shard_sizes)
            while lo < hi:
                mid = (lo + hi) // 2
                if global_idx < cumulative_sizes[mid]:
                    hi = mid
                else:
                    lo = mid + 1
            return lo - 1

        shard_groups = {}
        for idx in indices:
            s = find_shard(idx)
            shard_groups.setdefault(s, []).append(idx)

        sorted_indices = []
        for s in sorted(shard_groups.keys()):
            sorted_indices.extend(shard_groups[s])
        return sorted_indices


    # 为验证集和测试集生成排序后的索引
    val_indices_sorted = sort_indices_by_shard(val_indices, cumulative_sizes, shard_sizes)
    test_indices_sorted = sort_indices_by_shard(test_indices, cumulative_sizes, shard_sizes)


    #使用排序后的索引创建验证和测试数据集
    val_dataset = ShardedGraphDataset(processed_files, indices=val_indices_sorted, seed=seed)
    test_dataset = ShardedGraphDataset(processed_files, indices=test_indices_sorted , seed=seed)
    print("train_dataset:", len(train_dataset))
    print("val_dataset:", len(val_dataset))
    print("test_dataset:", len(test_dataset))

    # 特征维度确定阶段：从任意一个样本获取节点和边的特征维度
    sample_data = train_dataset[0]  # 获取第一个样本作为参考
    node_in_dim = sample_data.x.size(1)
    edge_in_dim = sample_data.edge_attr.size(1)
    print(f"节点特征维度: {node_in_dim}, 边特征维度: {edge_in_dim}")

    # 超参数配置阶段（可根据数据规模进行调整）
    #关于batch_size，是每次模型参数更新前，一次性输入到模型中的样本数量，假设有1000个样本，batch_size=4，则迭代1000/4=250个批次。
    batch_size = 16          # 批次大小：小样本时用小batch，大规模时可增大至32/64。
    hidden_dim = 64         # 隐藏层维度，可调整为128/256
    num_layers = 3          # GINE卷积层数量
    dropout = 0.3           # Dropout概率，用于防止过拟合
    lr = 0.001              # 学习率
    epochs = 200            # 训练轮数。假设有1000个样本，batch_size=4，则共迭代1000/4=250*100=25000个批次。
    patience = 100          # 早停耐心值：验证性能不提升时的最大等待轮数

    # 数据加载器创建阶段
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)  # 创建训练数据加载器，启用shuffle
    print("创建训练数据加载器完成,train_loader的len:",len(train_loader))
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)  # 创建验证数据加载器
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)  # 创建测试数据加载器

    # 模型和训练组件初始化阶段
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # 检测并选择计算设备
    #打印选择了什么设备，是GPU还是CPU
    print(f"使用设备: {device}")

    model = GINEClassifier(node_in_dim, edge_in_dim, hidden_dim, num_layers, dropout).to(device)  # 实例化模型并移动到指定设备
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # 创建Adam优化器
    criterion = nn.BCEWithLogitsLoss()  # 创建二分类交叉熵损失函数
    
    # 混合精度训练设置
    use_amp = True  # 是否使用混合精度训练
    scaler = torch.amp.GradScaler(enabled=use_amp and device.type == 'cuda')  # 创建梯度缩放器
    print(f"混合精度训练: {'启用' if use_amp and device.type == 'cuda' else '禁用'}")

    print("开始训练...")  # 打印训练开始提示
    best_val_auc = 0        # 初始化最佳验证AUC值
    best_epoch = 0          # 初始化最佳轮次
    counter = 0             # 初始化早停计数器

    start_time2 = time.time()

    for epoch in range(1, epochs + 1):  # 开始训练循环
        start_epoch = time.time()
        print(f"第{epoch}轮训练开始")

        # 每个 epoch 开始时重排训练集索引（分片间随机 + 分片内随机）
        train_dataset.reorder_by_shard()

        train_loss = train_epoch_amp(model, train_loader, optimizer, criterion, device, scaler, use_amp)  # 执行一轮训练并获取损失
        val_auc, val_acc = evaluate(model, val_loader, device)  # 在验证集上评估模型性能
        print(f"Epoch {epoch:03d} | Loss: {train_loss:.4f} | Val AUC: {val_auc:.4f} | Val Acc: {val_acc:.4f}")  # 打印训练进度
        end_epoch = time.time()
        print(f"Epoch {epoch:03d} | 耗时 {(end_epoch - start_epoch):.2f} 秒")
        # 早停机制与模型保存
        if val_auc > best_val_auc:  # 如果当前验证AUC优于历史最佳
            best_val_auc = val_auc  # 更新最佳验证AUC
            best_epoch = epoch      # 更新最佳轮次
            torch.save(model.state_dict(), "data/best_model.pth")  # 保存当前最佳模型
            counter = 0             # 重置早停计数器
        else:  # 如果验证性能没有提升
            counter += 1            # 增加早停计数器
            if counter >= patience:  # 如果超过耐心值
                print(f"早停在 epoch {epoch}")  # 打印早停信息
                break               # 结束训练循环


    # 测试阶段：加载最佳模型并在测试集上评估
    print(f"\n训练完成，最佳模型在 epoch {best_epoch}，验证 AUC = {best_val_auc:.4f}")  # 打印训练总结
    model.load_state_dict(torch.load("data/best_model.pth"))  # 加载最佳模型权重
    test_auc, test_acc = evaluate(model, test_loader, device)  # 在测试集上评估最终性能
    print(f"测试集结果: AUC = {test_auc:.4f}, Accuracy = {test_acc:.4f}")  # 打印测试结果

    end_time2 = time.time()
    print(f"训练完成，耗时 {(end_time2 - start_time2):.2f} 秒")

    # 扩展性建议：针对未来大规模数据处理的优化方案
    print("\n【扩展性建议】")  # 打印扩展性建议标题
    print("1. 当样本量增至50万时，建议使用 torch_geometric.loader.DataLoader 的 batch_size 根据GPU内存调整（如64/128）。")  # 批次大小调整建议
    print("2. 若内存无法一次性加载所有图，可改用 torch_geometric.data.InMemoryDataset 的子类，实现逐批读取。")  # 内存优化建议
    print("3. 对于超大规模数据，考虑使用分布式训练或采样邻居的 GraphSAINT 等方法。")  # 分布式训练建议
