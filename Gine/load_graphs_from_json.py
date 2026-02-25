# 导入JSON处理模块，用于读取保存的图数据
import json
# 导入PyTorch深度学习框架
import torch
# 从PyTorch Geometric导入图数据结构和数据加载器
from torch_geometric.data import Data
# 导入操作系统接口模块，用于文件路径操作
import os


# ==================== 第二部分：从 JSON 文件加载数据并训练 ====================
# 定义从JSON文件加载图数据的函数
def load_graphs_from_json(file_path):
    """
    从 JSON 文件加载图数据，返回 Data 对象列表。
    如果 file_path 不存在，则尝试加载该路径对应的所有分片文件（如 file_path_1.json, file_path_2.json, ...）。
    自动识别所有以 'vertex_feat' 开头的节点特征和以 'edge_feat' 开头的边特征，
    并按数字顺序拼接成节点特征矩阵和边特征矩阵。
    为每个分片文件单独保存对应的 processed_data.pt 文件，命名规则为：
    sample_graphs1.json -> processed_data1.pt
    """

    dir_name = os.path.dirname(file_path)
    base_name = os.path.basename(file_path)
    name_without_ext, ext = os.path.splitext(base_name)

    if os.path.exists(file_path):
        # 单个文件情况
        json_files = [file_path]
    else:
        # 尝试查找分片文件
        json_files = []
        index = 1
        while True:
            candidate = os.path.join(dir_name, f"{name_without_ext}_{index}{ext}")
            if os.path.exists(candidate):
                json_files.append(candidate)
                index += 1
            else:
                break
        if not json_files:
            raise FileNotFoundError(f"未找到文件: {file_path} 或其分片文件")
        print(f"找到 {len(json_files)} 个分片文件")

    # 为每个分片文件单独处理
    for file_index, jf in enumerate(json_files, 1):
        print(f"正在处理分片文件 {file_index}/{len(json_files)}: {jf}")
        data_list = []  # 为每个分片重新初始化data_list
        
        with open(jf, 'r') as f:
            samples = json.load(f)
    # 遍历所有加载的样本
        for sample in samples:
            # 建立节点ID到数组索引的映射关系
            vertex_ids = sample['vertex_ids']
            # print("vertex_ids:", vertex_ids)

            # 创建字典映射：节点ID -> 数组索引位置
            node_to_idx = {node_id: idx for idx, node_id in enumerate(vertex_ids)}
            # print("node_to_idx:", node_to_idx)

            # 构建边索引
            # 获取边的起始节点ID列表
            src_ids = sample['edge_src_ids']
            # print("src_ids:", src_ids)

            # 获取边的终止节点ID列表
            dst_ids = sample['edge_dst_ids']
            # print("dst_ids:", dst_ids)

            # 初始化边索引列表
            edge_index = []
            # 遍历所有边，将节点ID转换为索引
            for src, dst in zip(src_ids, dst_ids):
                # 添加边的起始和终止节点索引对
                edge_index.append([node_to_idx[src], node_to_idx[dst]])
            # 转换为PyTorch张量，并转置为[2, num_edges]格式，确保内存连续
            edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
            # print("edge_index:", edge_index)

            # 拼接所有节点特征
            # 筛选出所有以'vertex_feat'开头的键并按名称排序
            node_feat_keys = sorted([k for k in sample.keys() if k.startswith('vertex_feat')])
            # print("node_feat_keys:", node_feat_keys)

            # 初始化节点特征列表
            node_feat_list = []
            # 遍历所有节点特征键
            for key in node_feat_keys:
                # 获取对应的特征数据
                feat = sample[key]
                # 转换为PyTorch张量并添加到列表中
                node_feat_list.append(torch.tensor(feat, dtype=torch.float))
            # print("node_feat_list:", node_feat_list)

            # 沿特征维度(列)拼接所有节点特征
            x = torch.cat(node_feat_list, dim=1)
            # print('x:',x)

            # 拼接所有边特征
            # 筛选出所有以'edge_feat'开头的键并按名称排序
            edge_feat_keys = sorted([k for k in sample.keys() if k.startswith('edge_feat')])
            # print("edge_feat_keys:", edge_feat_keys)

            # 初始化边特征列表
            edge_feat_list = []
            # 遍历所有边特征键
            for key in edge_feat_keys:
                # 获取对应的特征数据
                feat = sample[key]
                # 若特征是一维列表（标量），扩展为二维格式
                if isinstance(feat[0], (int, float)):
                    # 将一维列表转换为二维列表[[val1], [val2], ...]
                    feat = [[f] for f in feat]
                # 转换为PyTorch张量并添加到列表中
                edge_feat_list.append(torch.tensor(feat, dtype=torch.float))
            # print("edge_feat_list:", edge_feat_list)

            # 沿特征维度(列)拼接所有边特征
            edge_attr = torch.cat(edge_feat_list, dim=1)
            # print('edge_attr:',edge_attr)

            # 处理样本标签
            y = torch.tensor([sample['label']], dtype=torch.float)
            # print('y:',y)

            # 创建PyTorch Geometric的Data对象
            data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
            # 将Data对象添加到结果列表中
            data_list.append(data)

        # 为当前分片保存对应的 processed_data.pt 文件
        save_path = os.path.join(dir_name, f'processed_data_{file_index}.pt')
        
        torch.save(data_list, save_path)
        print(f"分片 {file_index} 数据已保存至: {save_path}，共 {len(data_list)} 个样本")
        # print('data_list中第一个样本的信息:',data_list[0])
        # print('节点特征拼接后x:', data_list[0]['x'])
        # print('边特征拼接后edge_attr:', data_list[0]['edge_attr'])
        # print('标签y:', data_list[0]['y'])

        # 清空data_list,释放内存
        data_list.clear()

# 当脚本作为主程序运行时执行以下代码（仅用于测试）
if __name__ == "__main__":
    # 指定要加载的JSON文件路径
    save_path = "data/sample_graphs_1.json"
    # 调用函数加载图数据
    load_graphs_from_json(save_path)