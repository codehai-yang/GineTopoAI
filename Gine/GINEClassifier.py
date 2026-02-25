# 导入PyTorch神经网络模块，用于构建神经网络层和模型
import torch.nn as nn
# 导入PyTorch神经网络函数模块，包含激活函数、损失函数等
import torch.nn.functional as F
# 从PyTorch Geometric库导入GINEConv图卷积层和全局平均池化函数
from torch_geometric.nn import GINEConv, global_mean_pool


# ==================== 3. 定义 GINEConv 图神经网络分类模型 ====================
class GINEClassifier(nn.Module):  # 继承PyTorch的nn.Module基类，定义可训练的神经网络模型
    def __init__(self, node_in_dim, edge_in_dim, hidden_dim=128, num_layers=3, dropout=0.3):  # 构造函数，初始化模型参数
        super().__init__()  # 调用父类nn.Module的构造函数，初始化基础功能
        self.num_layers = num_layers  # 设置GINE卷积层数量
        self.dropout = dropout  # 设置dropout概率，用于防止过拟合

        # 节点特征编码器：将输入的节点特征维度映射到统一的隐藏层维度
        self.node_encoder = nn.Linear(node_in_dim, hidden_dim)  # 创建线性变换层，用于节点特征的维度转换

        # 构建多层GINE卷积网络结构
        self.convs = nn.ModuleList()  # 创建模块列表，用于存储多个GINE卷积层
        for _ in range(num_layers):  # 循环创建指定数量的GINE卷积层
            # 为每个GINE卷积层创建一个多层感知机(MLP)，用于节点特征的非线性变换
            mlp = nn.Sequential(  # 构建顺序容器，按顺序执行各个层
                nn.Linear(hidden_dim, hidden_dim),  # 第一层线性变换，保持维度不变
                nn.ReLU(),  # ReLU激活函数，引入非线性
                nn.Linear(hidden_dim, hidden_dim)  # 第二层线性变换，保持维度不变
            )  # MLP构建完成
            # 创建GINE卷积层，指定edge_dim参数使模型能够自动处理边特征
            conv = GINEConv(mlp, edge_dim=edge_in_dim)  # 实例化GINE卷积层，传入MLP和边特征维度
            self.convs.append(conv)  # 将构建好的卷积层添加到模块列表中

        # 分类头网络：将图级别的表示映射到二分类的logits输出
        self.classifier = nn.Sequential(  # 构建分类器的顺序网络结构
            nn.Linear(hidden_dim, hidden_dim // 2),  # 第一层：将隐藏维度减半，降低计算复杂度
            nn.ReLU(),  # ReLU激活函数
            nn.Dropout(dropout),  # Dropout层，随机丢弃神经元防止过拟合
            nn.Linear(hidden_dim // 2, 1)  # 最后一层：输出单个值用于二分类
        )  # 分类器网络构建完成

    def forward(self, data):  # 前向传播函数，定义数据在网络中的流动过程
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch  # 从数据对象中提取图结构信息

        # 第一步：节点特征编码
        x = self.node_encoder(x)  # 使用节点编码器将原始节点特征映射到隐藏空间

        # 第二步：通过多层GINE卷积进行图结构学习
        for conv in self.convs:  # 遍历所有的GINE卷积层
            x = conv(x, edge_index, edge_attr)  # 执行GINE卷积操作，聚合邻居信息
            x = F.relu(x)  # 应用ReLU激活函数
            x = F.dropout(x, p=self.dropout, training=self.training)  # 应用dropout，只在训练时生效

        # 第三步：全局池化获得整个图的表示向量
        graph_rep = global_mean_pool(x, batch)  # [batch_size, hidden_dim]  # 对每个图的所有节点特征求平均

        # 第四步：最终分类预测
        out = self.classifier(graph_rep)        # [batch_size, 1]  # 使用分类器网络生成预测结果
        return out.squeeze(-1)                   # 移除最后一个维度，返回一维张量作为二分类的logits输出