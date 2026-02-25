# 导入JSON处理模块，用于数据序列化和反序列化
import json
# 导入随机数生成模块，用于生成随机选择和标签
import random
# 导入操作系统接口模块，用于文件路径操作
import os
# 导入NumPy科学计算库，用于高效的数值计算
import numpy as np
# 导入PyTorch深度学习框架
import torch

# ==================== 第一部分：生成数据并保存为 JSON 文件 ====================
# 定义数据生成函数，用于创建图神经网络训练所需的图数据
def generate_data(save_path, num_samples, seed=42, samples_per_file=10000):
    """
    生成指定数量的图样本，以 JSON 格式保存到本地。
    参数:
        save_path: 文件保存路径（建议以 .json 结尾，如 "data/sample_graphs.json"）
        num_samples: 生成的样本数量
        seed: 随机种子，保证可重复性
        samples_per_file: 每个文件包含的样本数，默认为 10000
    """
    # 设置Python内置random模块的随机种子
    random.seed(seed)
    # 设置NumPy的随机种子
    np.random.seed(seed)
    # 设置PyTorch的随机种子
    torch.manual_seed(seed)

    # 解析基础路径，用于生成分片文件名
    dir_name = os.path.dirname(save_path)  # 目录部分
    base_name = os.path.basename(save_path)  # 带扩展名的文件名
    name_without_ext, ext = os.path.splitext(base_name)  # 分离文件名和扩展名（如 "sample_graphs", ".json"）

    # 确保保存目录存在
    if dir_name:  # 如果 save_path 包含目录
        os.makedirs(dir_name, exist_ok=True)

    # 初始化空列表用于存储所有生成的样本，初始化文件计数器
    batch_samples = []
    file_index = 1

    # 循环生成指定数量的样本
    for sample_idx in range(num_samples):
        # 生成166个节点ID，格式为N_1到N_166
        #TODO 长度改为175
        vertex_ids = [f"N_{i}" for i in range(1, 176)]
        # 计算节点总数
        num_nodes = len(vertex_ids)
        # 设定边的数量为211条
        num_edges = 211

        # 随机生成边（起点和终点均在节点ID中）
        # 为每条边随机选择起点节点ID
        edge_src_ids = [random.choice(vertex_ids) for _ in range(num_edges)]
        # 为每条边随机选择终点节点ID
        edge_dst_ids = [random.choice(vertex_ids) for _ in range(num_edges)]
        # 生成边的唯一标识符，格式为E_1到E_211
        edge_ids = [f"E_{i}" for i in range(1, num_edges + 1)]

        # 节点特征：三个特征，每个形状 [num_nodes, 175]
        # 生成第一个节点特征矩阵，包含166个节点，每个节点175维连续特征，保留3位小数
        vertex_feat1 = np.round(np.random.rand(num_nodes, 175), 3).tolist()
        # 生成第二个节点特征矩阵，同样为166×175的连续特征，保留3位小数
        vertex_feat2 = np.round(np.random.rand(num_nodes, 175), 3).tolist()
        # 生成第三个节点特征矩阵，166×175的二进制特征(0/1)
        #TODO 矩阵改为1维向量,具体看后面学习率
        vertex_feat3 = np.random.randint(0, 2, size=(num_nodes, 175)).tolist()  # 0/1特征

        # 边特征：第一个特征形状 [num_edges, 3]，第二个特征形状 [num_edges]（标量）
        # 生成边的第一个特征，211条边每条边3维二进制特征
        edge_feat1 = np.random.randint(0, 2, size=(num_edges, 3)).tolist()
        # 生成边的第二个特征，211个标量连续值特征，保留3位小数
        edge_feat2 = np.round(np.random.rand(num_edges), 3).tolist()  # 连续值

        # 为当前样本随机生成二分类标签(0或1)
        label = random.randint(0, 1)

        # 构造单个样本的字典结构
        sample = {
            "vertex_ids": vertex_ids,      # 节点ID列表
            "edge_src_ids": edge_src_ids,  # 边的起始节点ID列表
            "edge_dst_ids": edge_dst_ids,  # 边的终止节点ID列表
            "edge_ids": edge_ids,          # 边的唯一标识符列表
            "vertex_feat1": vertex_feat1,  # 第一个节点特征矩阵
            "vertex_feat2": vertex_feat2,  # 第二个节点特征矩阵
            "vertex_feat3": vertex_feat3,  # 第三个节点特征矩阵(二进制)
            "edge_feat1": edge_feat1,      # 边的第一个特征矩阵
            "edge_feat2": edge_feat2,      # 边的第二个特征向量
            "label": label                 # 样本标签
        }
        # 将构造好的样本添加到样本列表中
        batch_samples.append(sample)

        # 每生成 samples_per_file 个样本或已生成全部样本时，写入文件
        if (sample_idx + 1) % samples_per_file == 0 or (sample_idx + 1) == num_samples:
            # 构造当前批次的文件名（统一使用带编号的格式，如 sample_graphs_1.json）
            current_save_path = os.path.join(dir_name, f"{name_without_ext}_{file_index}{ext}")

            # 写入 JSON 文件
            with open(current_save_path, 'w') as f:
                json.dump(batch_samples, f, indent=2)

            print(f"已保存文件: {current_save_path} (样本 {sample_idx - len(batch_samples) + 2} 到 {sample_idx + 1})")

            # 清空批次列表，准备下一批
            batch_samples = []
            file_index += 1

    print(f"所有样本生成完成，共 {num_samples} 个，保存为 {file_index - 1} 个文件。")


# 当脚本作为主程序运行时执行以下代码（仅用于测试）
if __name__ == "__main__":
    # 指定数据保存的文件路径
    save_path = "data/sample_graphs.json"
    # 调用数据生成函数，生成50000个样本，分5批，每批10000个
    generate_data(save_path, 100, seed=42, samples_per_file=100)
    # 打印最终确认信息
    print(f"数据已生成在 {os.path.dirname(save_path)}")